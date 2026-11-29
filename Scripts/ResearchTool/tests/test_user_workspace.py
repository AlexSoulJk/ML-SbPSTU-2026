from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]


class UserWorkspaceTest(unittest.TestCase):
    def test_clean_user_profile_is_isolated_and_survives_restart(self) -> None:
        # A separate interpreter also verifies that no research DB module is imported.
        script = r'''
import hashlib
import json
import os
import sys
from pathlib import Path
from fastapi.testclient import TestClient
from Scripts.ResearchTool.backend.main import app
from Scripts.ResearchTool.backend.config import FOREST_STATE_DB_PATH
from Scripts.ResearchTool.backend.user_mode.storage import UserStore
from Scripts.ResearchTool.backend.user_mode.service import resource_status

def research_hash():
    return hashlib.sha256(FOREST_STATE_DB_PATH.read_bytes()).hexdigest() if FOREST_STATE_DB_PATH.exists() else None

before = research_hash()
with TestClient(app) as client:
    assert client.get('/').status_code == 200
    assert 'Анализ нарушений лесного покрова' in client.get('/').text
    assert client.get('/api/runtime').json()['research_enabled'] is False
    assert client.get('/?mode=research').status_code == 404
    for path in ['/api/forest/samples', '/api/forest/db-sync/candidates', '/api/kml/default', '/api/debug/config', '/cache/forest/anything']:
        assert client.get(path).status_code == 404, path
    assert client.post('/api/forest/import', json={}).status_code == 404
    assert client.get('/api/user/history').json()['items'] == []
    assert client.post('/api/user/points', json={'lat': 55, 'lon': 37, 'aoi': 4000}).status_code == 422
    assert client.post('/api/user/points', json={'lat': 90, 'lon': 37}).status_code == 422
    assert client.post('/api/user/points', json={'lat': 55, 'lon': 180}).status_code == 422
    assert client.post('/api/user/points', json={'lat': 55, 'lon': 179.9999}).status_code == 422
    response = client.post('/api/user/points', json={'lat': 55, 'lon': 37})
    assert response.status_code == 200, response.text
    blocked = response.json()
    assert blocked['selection_saved'] is False
    assert 'context_id' not in blocked['context']
    assert blocked['resources']['coverage_available'] is False
    assert all(not c['available'] for c in blocked['resources']['checks'])
    assert client.get('/api/user/history').json()['items'] == []
    settings = app.state.runtime
    # Prepare all required resources; merely having tiles is insufficient to save.
    settings.hansen_dir.mkdir(parents=True)
    (settings.hansen_dir / '60N_030E.tif').touch()
    assert client.post('/api/user/points', json={'lat': 55, 'lon': 37}).json()['selection_saved'] is False
    assert client.get('/api/user/history').json()['items'] == []
    for directory, artifact, producer in [
        ('remoteclip_logreg', 'classifier.joblib', 'REMOTECLIP_LOGREG'),
        ('xgboost', 'model.json', 'XGBOOST'),
    ]:
        folder = settings.models_dir / directory / 'v2'
        folder.mkdir(parents=True)
        (folder / artifact).touch()
        (folder / 'manifest.json').write_text(json.dumps({
            'producer_name': producer, 'producer_version': 'v2',
        }), encoding='utf-8')
    settings.checkpoint.touch()
    os.environ['CDSE_SH_CLIENT_ID'] = 'test-id'
    os.environ['CDSE_SH_CLIENT_SECRET'] = 'test-secret'
    response = client.post('/api/user/points', json={'lat': 55, 'lon': 37})
    assert response.status_code == 201, response.text
    selected = response.json()
    assert selected['selection_saved'] is True
    context = selected['context']
    assert context['status'] == 'SELECTED'
    assert context['aoi']['size_m'] == 2000
    assert context['events'] == [] and context['result'] is None
    assert selected['resources']['analysis_enabled'] is False
    assert selected['resources']['coverage_available'] is True
    assert all(c['available'] for c in selected['resources']['checks'])
    # AOI crosses a tile edge: do not persist this otherwise valid selection.
    edge = client.post('/api/user/points', json={'lat': 55, 'lon': 39.999})
    assert edge.status_code == 200
    assert edge.json()['selection_saved'] is False
    assert edge.json()['resources']['coverage_available'] is False
    assert edge.json()['resources']['message'] == 'Для этого региона пока нет данных.'
    assert len(client.get('/api/user/history').json()['items']) == 1
    assert client.get('/api/user/analyses/' + context['context_id']).json()['context'] == context
    assert client.get('/api/user/analyses/unknown').status_code == 404
    assert client.get('/api/user/history?limit=101').status_code == 422
    assert len(client.get('/api/user/history').json()['items']) == 1
    assert not any(k.endswith('forest.database') or k.endswith('forest.routes') for k in sys.modules)
    # File preparation does not imply the whole AOI has source coverage.
    bad_model = settings.models_dir / 'remoteclip_logreg' / 'v2'
    (bad_model / 'manifest.json').write_text('[]', encoding='utf-8')
    checked = client.get('/api/user/resources')
    assert checked.status_code == 200
    assert checked.json()['checks'][0]['available'] is False
    assert resource_status(settings, context)['coverage_available'] is True
    edge = client.post('/api/user/points', json={'lat': 55, 'lon': 39.999}).json()['context']
    assert resource_status(settings, edge)['coverage_available'] is False
    # Creating a new store simulates reopening the persistent history after restart.
    reopened = UserStore(settings.database_path)
    reopened.initialize()
    assert reopened.get(context['context_id']) == context
    reopened.engine.dispose()
    assert research_hash() == before
print(json.dumps({'status': 'PASS', 'research_database_unchanged': True, 'history_persistent': True}))
'''
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            environment = {
                **os.environ,
                "RESEARCH_TOOL_PROFILE": "user",
                "FOREST_USER_DATA_DIR": str(root / "user"),
                "FOREST_USER_CACHE_DIR": str(root / "cache"),
                "FOREST_USER_MODELS_DIR": str(root / "models"),
                "FOREST_USER_HANSEN_DIR": str(root / "tiles"),
                "REMOTECLIP_CHECKPOINT": str(root / "missing.pt"),
                "CDSE_SH_CLIENT_ID": "", "CDSE_SH_CLIENT_SECRET": "",
            }
            result = subprocess.run(
                [sys.executable, "-X", "utf8", "-c", script], cwd=ROOT,
                env=environment, capture_output=True, text=True, encoding="utf-8", timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
