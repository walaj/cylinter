"""Local web server for the browser interface (standard library only)."""

import argparse
import json
import logging
import pathlib
import re
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

import matplotlib

from ..config import Config
from ..modules.logTransform import logTransform
from ..modules.PCA import PCA
from .regions import UserError
from .session import STEPS, Session

# Plots are saved from a worker thread, where a GUI backend can crash. This
# must follow the imports above: pruneOutliers selects Qt when imported.
matplotlib.use('Agg')

logger = logging.getLogger(__name__)

STATIC = pathlib.Path(__file__).parent / 'static'
STATIC_FILES = {
    '': ('index.html', 'text/html; charset=utf-8'),
    'style.css': ('style.css', 'text/css; charset=utf-8'),
    'app.js': ('app.js', 'text/javascript; charset=utf-8'),
    'viewer.js': ('viewer.js', 'text/javascript; charset=utf-8'),
    'regions.js': ('regions.js', 'text/javascript; charset=utf-8'),
    'celltypes.js': ('celltypes.js', 'text/javascript; charset=utf-8'),
    'cellmap.js': ('cellmap.js', 'text/javascript; charset=utf-8'),
    'embedding.js': ('embedding.js', 'text/javascript; charset=utf-8'),
    'clusters.js': ('clusters.js', 'text/javascript; charset=utf-8'),
    'heatmap.js': ('heatmap.js', 'text/javascript; charset=utf-8'),
    'results.js': ('results.js', 'text/javascript; charset=utf-8'),
    'histogram.js': ('histogram.js', 'text/javascript; charset=utf-8'),
}
LOCAL_HOSTS = {'localhost', '127.0.0.1'}


class Handler(BaseHTTPRequestHandler):

    protocol_version = 'HTTP/1.1'
    session = None

    def do_GET(self):
        self._respond(self._get)

    def do_POST(self):
        self._respond(self._post)

    def _respond(self, handle):
        try:
            # always consume the body: the connection is reused
            length = int(self.headers.get('Content-Length') or 0)
            if length > 20_000_000:
                self.close_connection = True
                raise UserError('Request too large.')
            body = self.rfile.read(length)
            self._check_local()
            path = urlsplit(self.path).path.strip('/')
            handle([unquote(part) for part in path.split('/')], body)
        except UserError as e:
            self._json({'error': str(e)}, 409)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True  # the browser cancelled the request
        except (Exception, SystemExit) as e:  # helpers abort via sys.exit()
            logger.exception('Request failed: %s', self.path)
            self._json({
                'error': f'{str(e) or type(e).__name__}. '
                         'See the terminal running CyLinter for details.'
            }, 500)

    def _check_local(self):
        """Reject requests that other websites cause this browser to send."""
        host = (self.headers.get('Host') or '')
        if host.rsplit(':', 1)[0] not in LOCAL_HOSTS:
            raise UserError('Open CyLinter through localhost.')
        origin = self.headers.get('Origin')
        if origin and urlsplit(origin).netloc != host:
            raise UserError('Request from another website refused.')

    def _get(self, parts, _body):
        session = self.session
        if len(parts) == 1 and parts[0] in STATIC_FILES:
            name, kind = STATIC_FILES[parts[0]]
            return self._send((STATIC / name).read_bytes(), kind)
        if parts == ['api', 'state']:
            return self._json(session.state())
        if parts[0] == 'api' and len(parts) == 4 and parts[2] in STEPS:
            _, what, step, sample = parts
            if what == 'cells':
                return self._send(session.cells(step, sample))
            if STEPS[step].kind != 'cutoffs':
                raise UserError('This step has no histogram.')
            if what == 'histogram':
                return self._json(session.histogram(step, sample))
            if what == 'gmm':
                return self._json(session.gmm(step, sample))
        if parts[:2] == ['api', 'image'] and len(parts) == 3:
            return self._json(session.image(parts[2]))
        if parts[:2] == ['api', 'outliers'] and len(parts) == 4:
            return self._send(session.outliers(*parts[2:]))
        if parts[:2] == ['api', 'facets'] and len(parts) == 3:
            return self._json(session.facets(parts[2]))
        if parts[:2] == ['api', 'clusters'] and len(parts) in (3, 4):
            return self._get_clusters(session.clusters, *parts[2:])
        if parts[:2] == ['api', 'embedding'] and len(parts) in (3, 4):
            return self._get_clusters(session.embedding, *parts[2:])
        if parts == ['api', 'results', 'info']:
            return self._json(session.results.info())
        if parts[:3] == ['api', 'results', 'cells'] and len(parts) == 4:
            return self._send(session.results.cells(parts[3]))
        if parts[:3] == ['api', 'results', 'thumbnails'] and len(parts) == 6:
            return self._send(session.results.thumbnails(*parts[3:]))
        if parts[:2] == ['api', 'contrast'] and len(parts) == 5:
            what, channel, sample = parts[2:]
            if what in ('pixels', 'thumbnail'):
                return self._send(
                    getattr(session.contrast, what)(channel, sample))
        if parts[:2] == ['api', 'gates'] and len(parts) in (4, 5):
            what, *names = parts[2:]
            if what == 'cells' and len(names) == 2:
                return self._send(session.gates.cells(*names))
            if what == 'facets' and len(names) == 1:
                return self._json(session.gates.facets(*names))
            if what == 'patterns' and len(names) == 1:
                return self._send(session.gates.sample_patterns(*names))
        if parts[:2] == ['api', 'layer'] and len(parts) == 4:
            return self._json(session.layer(*parts[2:]))
        if parts[:2] == ['api', 'regions'] and len(parts) == 3:
            return self._json(session.regions(parts[2]))
        if parts[:2] == ['api', 'removed'] and len(parts) == 3:
            return self._send(session.removed(parts[2]))
        if (parts[:2] == ['api', 'tile'] and len(parts) == 7
                and all(re.fullmatch(r'\d{1,9}', p) for p in parts[4:])):
            sample, layer = parts[2:4]
            return self._send(
                session.tile(sample, layer, *map(int, parts[4:]))
            )
        self._json({'error': 'Not found.'}, 404)

    def _get_clusters(self, clusters, what, *size):
        if what == 'labels' and size:
            return self._send(clusters.labels(*size))
        if what in ('names', 'sweep', 'summary') and size and hasattr(
                clusters, what):
            return self._json(getattr(clusters, what)(*size))
        if what == 'info' and not size:
            return self._json(clusters.info())
        if what in ('cells', 'markers') and not size:
            return self._send(getattr(clusters, what)())
        self._json({'error': 'Not found.'}, 404)

    def _post(self, parts, body):
        if self.headers.get_content_type() != 'application/json':
            raise UserError('Expected a JSON request.')
        try:
            body = json.loads(body or b'{}')
        except ValueError:
            raise UserError('Request is not valid JSON.') from None
        if not isinstance(body, dict):
            raise UserError('Expected a JSON object.')
        if len(parts) == 4 and parts[:2] == ['api', 'cutoffs'] and self._has_cutoffs(parts[2]):
            self.session.set_cutoffs(
                parts[2], parts[3], body.get('lower'), body.get('upper')
            )
        elif len(parts) == 3 and parts[:2] == ['api', 'apply'] and parts[2] in STEPS:
            self.session.start_apply(parts[2])
        elif len(parts) == 3 and parts[:2] == ['api', 'regions']:
            self.session.edit_regions(parts[2], body)
        elif parts == ['api', 'clusters', 'start']:
            self.session.start_grouping('metaQC')
        elif parts == ['api', 'embedding', 'start']:
            self.session.start_grouping('clustering')
        elif parts == ['api', 'embedding', 'settings']:
            self.session.embedding.save(body.get('size'))
        elif parts == ['api', 'clusters', 'switch']:
            self.session.clusters.switch(body.get('on'))
        elif parts == ['api', 'clusters', 'settings']:
            self.session.clusters.save(
                body.get('size'), body.get('clean'), body.get('noisy'))
        elif len(parts) == 3 and parts[:2] == ['api', 'contrast']:
            self.session.contrast.save(
                parts[2], body.get('lower'), body.get('upper'))
        elif parts == ['api', 'gates', 'switch']:
            self.session.gates.switch(body.get('on'))
        elif parts == ['api', 'gates', 'preview']:  # changes nothing
            return self._json(self.session.gates.preview(body.get('classes')))
        elif parts == ['api', 'gates', 'classes']:
            self.session.gates.save_classes(body.get('classes'))
        elif len(parts) == 5 and parts[:3] == ['api', 'gates', 'save']:
            self.session.gates.save(
                parts[3], parts[4], body.get('gate'), body.get('rest') is True)
        else:
            return self._json({'error': 'Not found.'}, 404)
        self._json(self.session.state())

    @staticmethod
    def _has_cutoffs(step):
        return step in STEPS and STEPS[step].kind in ('cutoffs', 'percentiles')

    def _json(self, value, status=200):
        self._send(json.dumps(value).encode(), 'application/json', status)

    def _send(self, data, kind='application/octet-stream', status=200):
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


def make_server(session, port):
    """Bound to this computer only: there is no login."""
    handler = type('SessionHandler', (Handler,), {'session': session})
    return Server(('127.0.0.1', port), handler)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='cylinter-web',
        description='Run CyLinter in a browser.'
    )
    parser.add_argument('config', type=pathlib.Path,
                        help='Path to the configuration YAML file')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-browser', action='store_true',
                        help='Print the address instead of opening it')
    args = parser.parse_args(argv)
    if not args.config.exists():
        parser.error(f'config path does not exist: {args.config}')

    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    config_path = args.config.resolve()
    session = Session(Config.from_path(config_path), config_path)
    session.import_cells()
    session.run_automatic(logTransform)
    session.run_automatic(PCA)
    try:
        server = make_server(session, args.port)
    except OSError as e:
        parser.error(f'cannot use port {args.port} ({e.strerror}); '
                     'choose another with --port')

    url = f'http://localhost:{server.server_address[1]}/'
    print(f'CyLinter is running at {url} (press Ctrl+C to stop)', flush=True)
    if not args.no_browser:
        threading.Timer(0.3, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    return 0
