# Tela para assistir: python server.py  ->  http://127.0.0.1:8765
import json, os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent
OUT_ROOT = (ROOT / 'out').resolve()
TEX_ROOT = (ROOT / 'models' / 'textures').resolve()


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split('?')[0]
        if path == '/versions':
            done = sorted(ROOT.glob('out/*/v*/preview.png'), key=os.path.getmtime, reverse=True)
            body = json.dumps([p.parent.relative_to(ROOT).as_posix() for p in done]).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == '/':
            self.path = '/viewer.html'
        elif path.startswith('/textures/'):
            rel = unquote(path[len('/textures/'):]).lstrip('/')
            try:
                target = (TEX_ROOT / rel).resolve()
            except OSError:
                return self.send_error(404)
            if not target.is_relative_to(TEX_ROOT) or not target.is_file():
                return self.send_error(404)
            self.path = '/models/textures/' + target.relative_to(TEX_ROOT).as_posix()
        else:
            rel = unquote(path).lstrip('/')
            try:
                target = (ROOT / rel).resolve()
            except OSError:
                return self.send_error(404)
            if not target.is_relative_to(OUT_ROOT) or not target.is_file():
                return self.send_error(404)  # só a tela e os resultados são servidos
        super().do_GET()

    def log_message(self, *args):
        pass


if __name__ == '__main__':
    ThreadingHTTPServer(('127.0.0.1', 8765), partial(Handler, directory=str(ROOT))).serve_forever()
