"""Optional real OpenGL check. Run with MiniWorld installed."""
import numpy as np
import pytest

from langgraph_agent.landmark_eval.world import advance, at, layout, marks, renderer


@pytest.mark.parametrize('level', ['L0', 'L1', 'L2'])
def test_renderer(level):
    pytest.importorskip('miniworld')
    g = layout(41001)
    m = marks(g, level)
    env = renderer(g, m)
    try:
        assert env.geometry.edges == g.edges and env.box not in env.entities
        moved = 0
        for cell in g.cells:
            for h in range(4):
                frame = at(env, cell, h)
                assert frame.shape == (224, 224, 3)
                if m:
                    color = np.rint(np.asarray(m[cell]['rgb'])*255)
                    local = frame[-48:].astype(int)
                    assert (np.max(abs(local-color), axis=2) <= 3).sum() > 200
                    assert (np.min(local, axis=2) >= 250).sum() > 12
                if cell == (0, 0):
                    np.testing.assert_array_equal(frame, at(env, cell, h))
                target = advance(cell, h)
                _, _, done, _, info = env.step(2)
                ok = target in g.adjacency[cell]
                moved += int(ok)
                assert not done and info['cell'] == (target if ok else cell)
                assert info['stop_reason'] == ('moved' if ok else 'blocked')
        assert moved == 2*len(g.edges)
    finally:
        env.close()
        env.shadow_window.close()


def test_endpoint_pipeline(tmp_path, monkeypatch):
    """Exercise PNG, actual HTTP client protocol and paired scoring without a server."""
    pytest.importorskip('miniworld')
    import httpx
    from langgraph_agent.landmark_eval.__main__ import main
    from langgraph_agent.landmark_eval.report import load
    calls = []

    async def get(self, url, **kwargs):
        assert url == 'http://example.invalid/v1/models'
        return httpx.Response(200, request=httpx.Request('GET', url), json={'data': [{'id': 'fake'}]})

    async def post(self, url, *, json, **kwargs):
        assert url == 'http://example.invalid/v1/chat/completions'
        content = json['messages'][0]['content']
        prompt = content[-1]['text']
        assert all(c['image_url']['url'].startswith('data:image/png;base64,') for c in content[:-1])
        if prompt.startswith('Identify'):
            assert len(content) == 2
            answer = 'blue_circle'
        else:
            assert len(content) == 4
            answer = 'LEFT' if 'branch: LEFT' in prompt else 'RIGHT'
        calls.append(prompt)
        return httpx.Response(200, request=httpx.Request('POST', url),
                              json={'choices': [{'message': {'content': answer}, 'finish_reason': 'stop'}]})

    monkeypatch.setattr(httpx.AsyncClient, 'get', get)
    monkeypatch.setattr(httpx.AsyncClient, 'post', post)
    monkeypatch.setenv('LANDMARK_URL', 'http://example.invalid/v1')
    args = ['maze', '--out', str(tmp_path), '--seeds', '41001', '--levels', 'L1',
            '--episodes', '1', '--pairs', '2', '--updates', '0', '--endpoint-model', 'fake',
            '--checkpoint', 'mock', '--writer', 'vlm', '--actors', 'none', 'oracle', 'wrong',
            'graph', 'context', 'random', 'slot_0', 'text', 'rag']
    main(args)
    dest = tmp_path/'41001_L1'/'1.json'
    rec = load(dest)
    assert len(rec['actors']) == 36 and rec['writes']
    assert all(row['correct'] == (row['arm'] == 'oracle') for row in rec['actors']
               if row['arm'] in ('oracle', 'wrong'))
    assert calls
    calls.clear()
    dest.unlink()
    main(args)
    assert not calls
