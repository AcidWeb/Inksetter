"""

python -m tests.smoke

These tests were created entirely by Claude.
The way is shut. It was made by those who are dead, and the dead keep it, until the time comes. The way is shut.

"""

import ast
import base64
import contextlib
import asyncio
import gzip
import functools
import inspect
import io
import itertools
import json
import math
import os
import pathlib
import re
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import zipfile
import zlib
from unittest import mock

TMP = tempfile.mkdtemp(prefix='inksetter-smoke-')
os.environ.setdefault('UPSTREAM_CATALOG', 'http://127.0.0.1:8899/opds/v1.2/catalog')
os.environ.setdefault('PUBLIC_BASE', 'http://proxy.test')
os.environ.setdefault('CACHE_DIR', TMP)
os.environ.setdefault('PREFETCH', '2')
os.environ.setdefault('LOG_LEVEL', 'WARNING')

import dataclasses  # noqa: E402
import socket  # noqa: E402
import importlib  # noqa: E402
import importlib.resources  # noqa: E402

import httpx  # noqa: E402
import numpy as np  # noqa: E402
import pyvips  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, Header, Request, Response  # noqa: E402
from fastapi.responses import StreamingResponse  # noqa: E402

from inksetter import cache as cache_mod  # noqa: E402
from inksetter import settings as settings_mod  # noqa: E402
from inksetter import app as app_mod  # noqa: E402
from inksetter.app import app  # noqa: E402
from inksetter import cores  # noqa: E402
from inksetter import __main__ as entry  # noqa: E402
from inksetter.imaging import cbz, deblock, folio, pipeline, profiles, webtoon  # noqa: E402
from inksetter import web  # noqa: E402
from inksetter import kavita  # noqa: E402
from lxml import etree  # noqa: E402
from inksetter.opds import rewrite  # noqa: E402
from inksetter.opds.rewrite import encode_token  # noqa: E402
from inksetter.opds.upstream import client as up_client  # noqa: E402

PSE_REL = 'http://vaemendis.net/opds-pse/stream'

FEED = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:pse="http://vaemendis.net/opds-pse/ns">
 <title>Fake</title>
 <link rel="self" type="application/atom+xml;profile=opds-catalog"
       href="/opds/v1.2/catalog"/>
 <link rel="search" type="application/opensearchdescription+xml" href="/opds/v1.2/search"/>
 <entry><title>Vol 1</title>
  <link rel="http://opds-spec.org/image" type="image/jpeg"
        href="/opds/v1.2/books/7/thumbnail"/>
  <link rel="http://opds-spec.org/acquisition" type="application/vnd.comicbook+zip"
        href="/opds/v1.2/books/7/file" length="41943040"/>
  <link rel="__PSE_REL__" type="image/jpeg"
        href="/opds/v1.2/books/7/pages/{pageNumber}?zero_based=true&amp;maxWidth={maxWidth}"
        pse:count="3" pse:lastRead="2"/>
 </entry>
</feed>""".replace('__PSE_REL__', PSE_REL)


NAV_FEED = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
 <title>Shelves</title>
 <link rel="self" type="application/atom+xml;profile=opds-catalog" href="/opds/v1.2/nav"/>
 <link rel="up" type="application/atom+xml;profile=opds-catalog" href="/opds/v1.2/catalog"/>
 <link rel="next" type="application/atom+xml;profile=opds-catalog" href="/opds/v1.2/nav?p=2"/>
 <entry><title>Shelf &lt;script&gt;alert(1)&lt;/script&gt;</title>
  <summary>twelve of them</summary>
  <link rel="subsection" type="application/atom+xml;profile=opds-catalog"
        href="/opds/v1.2/mid"/>
  <link rel="previous" type="application/atom+xml;profile=opds-catalog"
        href="/opds/v1.2/nav?entrys-own"/>
  <link rel="http://opds-spec.org/image" type="image/jpeg"
        href="/opds/v1.2/books/7/thumbnail"/>
 </entry>
</feed>"""


def fake_colour_page(w: int = 1600, h: int = 2400) -> bytes:
    rgb = np.full((h, w, 3), 255, np.uint8)
    _yy, xx = np.mgrid[0:h, 0:w]
    rgb[200 : h // 2, 150 : w // 2] = (200, 40, 40)
    rgb[200 : h // 2, w // 2 : w - 150] = (40, 90, 200)
    rgb[h // 2 + 100 : h - 300, 150 : w - 150] = (240, 200, 60)
    fine = np.zeros((h, w), bool)
    fine[h // 2 + 200 : h - 400, 250 : w - 250] = ((xx // 2) % 2).astype(bool)[h // 2 + 200 : h - 400, 250 : w - 250]
    rgb[fine] = (20, 160, 80)
    rgb[h - 250 : h - 200, 200 : w - 200] = 0
    return pyvips.Image.new_from_memory(rgb.tobytes(), w, h, 3, 'uchar').jpegsave_buffer(Q=95)


_PAGE_SUFFIXES = ('.png', '.jpg', '.webp')


def fake_page(n: int, w: int = 1600, h: int = 2400) -> bytes:
    a = np.full((h, w), 255, np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    tone = (((xx // 3 + yy // 3) % 2) * 255).astype(np.uint8)
    a[200 : h - 200, 150 : w - 150] = tone[200 : h - 200, 150 : w - 150]
    a[300 * (n + 1) : 300 * (n + 1) + 80, 200 : w - 200] = 0
    return pyvips.Image.new_from_memory(a.tobytes(), w, h, 1, 'uchar').jpegsave_buffer(Q=92)


def half_decodable() -> bytes:
    a = np.full((1500, 800, 3), 255, np.uint8)
    a[200:1300, 100:700] = (200, 30, 30)
    blob = bytearray(pyvips.Image.new_from_memory(a.tobytes(), 800, 1500, 3, 'uchar').gifsave_buffer())
    for i in range(len(blob) // 2, len(blob) - 2):
        blob[i] = (blob[i] * 7 + 13) & 0xFF
    return bytes(blob)


def _cbz_bytes(pages: int = 3) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        z.writestr('ComicInfo.xml', '<ComicInfo/>')
        for i in range(pages):
            z.writestr(f'p{i:03d}.jpg', fake_page(i))
    return buf.getvalue()


upstream = FastAPI()


@upstream.get('/opds/v1.2/catalog')
def _catalog():
    return Response(FEED, media_type='application/atom+xml;profile=opds-catalog')


MID_FEED = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
 <title>Manga</title>
 <link rel="self" type="application/atom+xml;profile=opds-catalog" href="/opds/v1.2/mid"/>
 <entry><title>A Series</title>
  <link rel="subsection" type="application/atom+xml;profile=opds-catalog"
        href="/opds/v1.2/catalog"/>
 </entry>
</feed>"""


@upstream.get('/opds/v1.2/mid')
def _mid():
    return Response(MID_FEED, media_type='application/atom+xml;profile=opds-catalog')


@upstream.get('/opds/v1.2/guarded')
def _guarded(authorization: str = Header(default='')):
    if authorization != 'Basic Zm9vOmJhcg==':
        return Response(
            'denied',
            status_code=401,
            headers={'www-authenticate': 'Basic realm="Komga", charset="UTF-8"'},
        )
    return Response(FEED, media_type='application/atom+xml;profile=opds-catalog')


@upstream.get('/opds/v1.2/silent401')
def _silent_401():
    return Response('denied', status_code=401)


@upstream.get('/opds/v1.2/forbidden')
def _forbidden():
    return Response('no', status_code=403, headers={'www-authenticate': 'Basic realm="nope"'})


@upstream.get('/opds/v1.2/nav')
def _nav():
    return Response(NAV_FEED, media_type='application/atom+xml;profile=opds-catalog')


@upstream.get('/opds/v1.2/negotiate')
def _negotiate(accept: str = Header(default='')):
    if 'text/html' in accept:
        return Response('<html><body>upstream html</body></html>', media_type='text/html')
    return Response(FEED, media_type='application/atom+xml;profile=opds-catalog')


@upstream.get('/opds/v1.2/search')
def _osd():
    return Response(
        '<?xml version="1.0"?>'
        '<OpenSearchDescription xmlns="http://a9.com/-/spec/opensearch/1.1/">'
        '<Url type="application/atom+xml"'
        ' template="http://127.0.0.1:8899/opds/v1.2/series?search={searchTerms}"/>'
        '</OpenSearchDescription>',
        media_type='application/opensearchdescription+xml',
    )


@upstream.get('/opds/v1.2/series')
def _series(search: str = ''):
    return Response(FEED.replace('<title>Fake', f'<title>hits:{search}'), media_type='application/atom+xml')


@upstream.get('/opds/v1.2/books/7/pages/{n}')
def _page(n: int, zero_based: bool = False, maxWidth: int = 0):  # noqa: ARG001
    if n >= 100:
        return Response(fake_colour_page(2400, 3200), media_type='image/jpeg')
    if n >= 50:
        return Response(fake_page(n, 2400, 3200), media_type='image/jpeg')
    return Response(fake_page(n), media_type='image/jpeg')


@upstream.get('/opds/v1.2/books/7/thumbnail')
def _thumb():
    return Response(fake_page(0), media_type='image/jpeg')


NARROW_COVER = fake_colour_page(1000, 1600)
MANGA_INFO = (
    '<?xml version="1.0"?><ComicInfo xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
    '<Writer>BlueBrand, Fujimaru</Writer><Penciller>Someone Else</Penciller>'
    '<Manga>YesAndRightToLeft</Manga></ComicInfo>'
)


def _pages_cbz(info: str | None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        if info is not None:
            z.writestr('ComicInfo.xml', info)
        for i in range(2):
            z.writestr(f'p{i:03d}.jpg', fake_page(i))
    return buf.getvalue()


@upstream.get('/opds/v1.2/manga.cbz')
def _manga_cbz():
    return Response(_pages_cbz(MANGA_INFO), media_type='application/vnd.comicbook+zip')


@upstream.get('/opds/v1.2/bare.cbz')
def _bare_cbz():
    return Response(_pages_cbz(None), media_type='application/vnd.comicbook+zip')


@upstream.get('/opds/v1.2/narrow-cover')
def _narrow_cover():
    return Response(NARROW_COVER, media_type='image/jpeg')


FEED_V2 = {
    'metadata': {'title': 'Fake v2'},
    'links': [
        {'rel': 'self', 'href': '/opds/v2/catalog', 'type': 'application/opds+json'},
        {'rel': 'search', 'href': '/opds/v2/search{?query}', 'type': 'application/opds+json', 'templated': True},
    ],
    'publications': [
        {
            'metadata': {'title': 'Vol 1'},
            'images': [{'href': '/opds/v1.2/books/7/thumbnail', 'type': 'image/jpeg'}],
            'links': [
                {
                    'rel': 'http://opds-spec.org/acquisition',
                    'href': '/opds/v1.2/books/7/file',
                    'type': 'application/vnd.comicbook+zip',
                },
                {'rel': 'alternate', 'href': '/opds/v2/books/7/manifest', 'type': 'application/divina+json'},
            ],
        }
    ],
}


@upstream.get('/opds/v2/catalog')
def _catalog_v2():
    return Response(json.dumps(FEED_V2), media_type='application/opds+json')


@upstream.get('/opds/v2/search')
def _search_v2(query: str = ''):
    doc = dict(FEED_V2)
    doc['metadata'] = {'title': f'v2hits:{query}'}
    return Response(json.dumps(doc), media_type='application/opds+json')


@upstream.get('/opds/nego')
def _negotiated(accept: str = Header(default='')):
    if 'opds+json' in accept:
        return Response(json.dumps(FEED_V2), media_type='application/opds+json')
    return Response(FEED, media_type='application/atom+xml;profile=opds-catalog')


@upstream.get('/opds/v2/books/7/manifest')
def _manifest():
    return Response(
        json.dumps(
            {
                'metadata': {'title': 'Vol 1', 'numberOfPages': 3},
                'links': [{'rel': 'self', 'href': '/opds/v2/books/7/manifest', 'type': 'application/divina+json'}],
                'images': [{'href': '/opds/v1.2/books/7/thumbnail', 'type': 'image/jpeg'}],
                'readingOrder': [
                    {'href': f'/opds/v1.2/books/7/pages/{n}', 'type': 'image/jpeg', 'width': 2400, 'height': 3200}
                    for n in (50, 51, 52)
                ],
            }
        ),
        media_type='application/divina+json',
    )


@upstream.get('/opds/v2/books/8/manifest')
def _manifest_epub():
    return Response(
        json.dumps(
            {
                'metadata': {'title': 'A novel'},
                'readingOrder': [
                    {'href': '/opds/v2/books/8/ch1.xhtml', 'type': 'application/xhtml+xml'},
                ],
                'resources': [
                    {'href': '/opds/v2/books/8/style.css', 'type': 'text/css'},
                    {'href': '/opds/v1.2/books/7/thumbnail', 'type': 'image/jpeg'},
                ],
            }
        ),
        media_type='application/webpub+json',
    )


@upstream.get('/opds/v2/books/8/ch1.xhtml')
def _chapter():
    return Response('<html><body>chapter one</body></html>', media_type='application/xhtml+xml')


@upstream.get('/opds/v1.2/redirect')
def _redirect():
    return Response(status_code=302, headers={'location': 'http://169.254.169.254/latest/meta-data'})


@upstream.get('/opds/v1.2/gz/file.cbz')
def _gz_file():
    inner = _cbz_bytes()
    body = gzip.compress(inner)
    return Response(
        body,
        media_type='application/vnd.comicbook+zip',
        headers={'content-encoding': 'gzip', 'content-length': str(len(body))},
    )


_RANGED = {'requests': 0, 'bytes': 0, 'whole': 0}
_RANGED_BODY = _cbz_bytes(4)


@upstream.get('/opds/v1.2/ranged/file.cbz')
def _ranged_file(request: Request):
    body = _RANGED_BODY
    rng = request.headers.get('range')
    if 'identity' not in (request.headers.get('accept-encoding') or ''):
        _RANGED['whole'] += 1
        packed = gzip.compress(body)
        return Response(
            packed,
            media_type='application/vnd.comicbook+zip',
            headers={'content-encoding': 'gzip'},
        )
    if not rng:
        _RANGED['whole'] += 1
        return Response(body, media_type='application/vnd.comicbook+zip')
    first, _, last = rng.partition('=')[2].partition('-')
    lo = int(first)
    hi = int(last) if last else len(body) - 1
    if lo >= len(body) or lo > hi:
        return Response(status_code=416, headers={'content-range': f'bytes */{len(body)}'})
    hi = min(hi, len(body) - 1)
    piece = body[lo : hi + 1]
    _RANGED['requests'] += 1
    _RANGED['bytes'] += len(piece)
    return Response(
        piece,
        status_code=206,
        media_type='application/vnd.comicbook+zip',
        headers={'content-range': f'bytes {lo}-{hi}/{len(body)}'},
    )


def _large_entries_cbz() -> bytes:
    rng = np.random.default_rng(3)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_STORED) as z:
        for i, size in enumerate((1_500_000, 3_300_000, 700_000, 2_100_000, 1 << 20)):
            z.writestr(f'p{i:03d}.jpg', rng.integers(0, 256, size, dtype=np.uint8).tobytes())
    return buf.getvalue()


_RANGED_LARGE = {'requests': 0, 'bytes': 0}
_RANGED_LARGE_BODY = _large_entries_cbz()


@upstream.get('/opds/v1.2/ranged-large/file.cbz')
def _ranged_large_file(request: Request):
    body = _RANGED_LARGE_BODY
    rng = request.headers.get('range')
    if not rng:
        return Response(body, media_type='application/vnd.comicbook+zip')
    first, _, last = rng.partition('=')[2].partition('-')
    lo = int(first)
    hi = min(int(last) if last else len(body) - 1, len(body) - 1)
    if lo >= len(body) or lo > hi:
        return Response(status_code=416, headers={'content-range': f'bytes */{len(body)}'})
    _RANGED_LARGE['requests'] += 1
    _RANGED_LARGE['bytes'] += hi + 1 - lo
    return Response(
        body[lo : hi + 1],
        status_code=206,
        media_type='application/vnd.comicbook+zip',
        headers={'content-range': f'bytes {lo}-{hi}/{len(body)}'},
    )


_BIG = {'yielded': 0}
_BIG_CHUNK = 64 * 1024
_BIG_TOTAL = 32 * 1024 * 1024


@upstream.get('/opds/v1.2/norange-big/file.cbz')
def _norange_big():
    def gen():
        blob = b'\0' * _BIG_CHUNK
        sent = 0
        while sent < _BIG_TOTAL:
            _BIG['yielded'] += _BIG_CHUNK
            sent += _BIG_CHUNK
            yield blob

    return StreamingResponse(gen(), media_type='application/vnd.comicbook+zip')


@upstream.get('/opds/v1.2/liar/file.cbz')
def _liar_file():
    return Response(
        _RANGED_BODY,
        media_type='application/vnd.comicbook+zip',
        headers={'content-range': f'bytes 0-0/{len(_RANGED_BODY)}'},
    )


@upstream.get('/opds/v1.2/norange/file.cbz')
def _norange_file():
    return Response(_RANGED_BODY, media_type='application/vnd.comicbook+zip')


@upstream.get('/opds/v1.2/books/7/file')
def _file():
    return Response(
        _cbz_bytes(),
        media_type='application/vnd.comicbook+zip',
        headers={'content-disposition': 'attachment; filename="Fake Vol 1.cbz"'},
    )


KOSYNC: dict = {'files': {}, 'progress': {}, 'calls': [], 'failing': 0}


@upstream.get('/api/koreader/{key}/users/auth')
def _ko_auth(key: str):
    if key != SEAL_KEY:
        return Response(status_code=401)
    if KOSYNC['failing']:
        return Response('Kavita is restarting', status_code=KOSYNC['failing'], media_type='text/plain')
    return {'username': 'reader'}


@upstream.put('/api/koreader/{key}/syncs/progress')
async def _ko_push(key: str, request: Request):
    if key != SEAL_KEY:
        return Response(status_code=401)
    if KOSYNC['failing']:
        return Response('Kavita is restarting', status_code=KOSYNC['failing'], media_type='text/plain')
    body = await request.json()
    KOSYNC['calls'].append(('PUT', body))
    doc = str(body.get('document', '')).upper()
    if doc not in KOSYNC['files']:
        return Response('file-missing', status_code=400, media_type='text/plain')
    KOSYNC['progress'][doc] = int(body['progress'])
    return {'document': body['document'], 'timestamp': 1700000000}


@upstream.get('/api/koreader/{key}/syncs/progress/{doc}')
def _ko_pull(key: str, doc: str):
    if key != SEAL_KEY:
        return Response(status_code=401)
    if KOSYNC['failing']:
        return Response('Kavita is restarting', status_code=KOSYNC['failing'], media_type='text/plain')
    KOSYNC['calls'].append(('GET', doc))
    pages = KOSYNC['files'].get(doc.upper())
    if pages is None:
        return Response('file-missing', status_code=400, media_type='text/plain')
    at = KOSYNC['progress'].get(doc.upper(), 0)
    return {
        'document': doc,
        'progress': str(at),
        'percentage': max(0, at - 1) / pages,
        'device': 'Kavita',
        'device_id': 'ABC123',
        'timestamp': 1700000000,
    }


@upstream.api_route('/moved/{rest:path}', methods=['GET', 'POST', 'PUT'])
def _ko_moved(rest: str, request: Request):
    query = f'?{request.url.query}' if request.url.query else ''
    return Response(status_code=308, headers={'location': f'/{rest}{query}'})


KAVITA_API: dict = {'auth': [], 'asked': []}
_KAVITA_JWT = 'Bearer JWT-real'


@upstream.post('/api/Plugin/authenticate')
def _kv_auth(request: Request):
    KAVITA_API['auth'].append(request.url.query)
    if request.query_params.get('apiKey') != SEAL_KEY:
        return Response(status_code=401)
    return {'token': _KAVITA_JWT.removeprefix('Bearer ')}


@upstream.get('/api/Series/metadata')
def _kv_metadata(seriesId: int, authorization: str = Header(default='')):
    KAVITA_API['asked'].append(('metadata', seriesId))
    if authorization != _KAVITA_JWT:
        return Response(status_code=401)
    return {'summary': 'Followed', 'writers': [], 'genres': []}


@upstream.get('/api/Series/volumes')
def _kv_volumes(seriesId: int, authorization: str = Header(default='')):
    KAVITA_API['asked'].append(('volumes', seriesId))
    if authorization != _KAVITA_JWT:
        return Response(status_code=401)
    return [{'id': 265, 'minNumber': 1, 'coverImageLocked': False, 'hasCoverImage': True}]


@upstream.get('/api/Library/type')
def _kv_library(libraryId: int, authorization: str = Header(default='')):
    KAVITA_API['asked'].append(('library', libraryId))
    if authorization != _KAVITA_JWT:
        return Response(status_code=401)
    return 0


@upstream.get('/api/Reader/get-progress')
def _kv_progress(chapterId: int, authorization: str = Header(default='')):
    KAVITA_API['asked'].append(('progress', chapterId))
    if authorization != _KAVITA_JWT:
        return Response(status_code=401)
    if chapterId == 503:
        return Response('Kavita is starting up', status_code=503)
    held = [n for ch, n in KAVITA_STREAM['saved'] if ch == chapterId]
    ids = {'volumeId': 3, 'chapterId': chapterId, 'pageNum': held[-1], 'seriesId': 2, 'libraryId': 1} if held else {}
    body = ids or {'volumeId': 0, 'chapterId': chapterId, 'pageNum': 0, 'seriesId': 0, 'libraryId': 0}
    shown = {**body, 'bookScrollId': None, 'lastModifiedUtc': '2026-10-14T10:00:00Z'}
    return Response(json.dumps(shown, separators=(',', ':')), media_type='application/json')


@upstream.get('/api/Series/{sid:int}')
def _kv_series(sid: int, authorization: str = Header(default='')):
    KAVITA_API['asked'].append(('series', sid))
    if authorization != _KAVITA_JWT:
        return Response(status_code=401)
    return {'name': 'Redirected Manga', 'format': 1, 'libraryId': 3}


@upstream.get('/strayed/{rest:path}')
def _ko_strayed(rest: str):
    return Response(status_code=302, headers={'location': f'http://127.0.0.1:8898/{rest}'})


CREDS_SEEN: dict[str, str | None] = {}


@upstream.get('/opds/v1.2/sidehop')
def _sidehop():
    return Response(status_code=302, headers={'location': 'http://localhost:8899/opds/v1.2/collect'})


@upstream.get('/opds/v1.2/collect')
def _collect(authorization: str = Header(default=''), cookie: str = Header(default='')):
    CREDS_SEEN['authorization'] = authorization
    CREDS_SEEN['cookie'] = cookie
    return Response(b'collected', media_type='application/octet-stream')


@upstream.get('/opds/v1.2/empty-feed')
def _empty_feed():
    return Response(b'', media_type='application/atom+xml')


@upstream.get('/opds/v1.2/binary-feed')
def _binary_feed():
    return Response(b'\x00\x01\x02not xml', media_type='application/atom+xml')


@upstream.get('/opds/v1.2/tarball.tgz')
def _tarball():
    return Response(gzip.compress(b'definitely not a zip'), media_type='application/gzip')


@upstream.get('/opds/v1.2/corrupt.cbz')
def _corrupt():
    return Response(b'PK\x03\x04truncated-and-broken', media_type='application/vnd.comicbook+zip')


@upstream.get('/opds/v1.2/plain.cbz')
def _plain_cbz():
    return Response(_cbz_bytes(4), media_type='application/vnd.comicbook+zip')


@upstream.get('/opds/v1.2/withicon')
def _feed_with_icon():
    body = (
        '<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">'
        '<title>t</title><id>urn:x</id>'
        '<icon>/api/opds/SECRETKEY123/favicon</icon>'
        '<logo>http://127.0.0.1:8899/api/opds/SECRETKEY123/logo.png</logo>'
        '<link rel="start" href="/api/opds/SECRETKEY123" '
        'type="application/atom+xml;profile=opds-catalog"/>'
        '</feed>'
    )
    return Response(body, media_type='application/atom+xml;profile=opds-catalog')


@upstream.get('/opds/v1.2/notanimage')
def _not_an_image():
    return Response(b'<html>no</html>', media_type='image/jpeg')


@upstream.get('/opds/v1.2/emptyimage')
def _empty_image():
    return Response(b'', media_type='image/jpeg')


@upstream.get('/opds/v1.2/halfimage')
def _half_image():
    return Response(half_decodable(), media_type='image/gif')


def _epub_bytes(strict: bool) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        if strict:
            z.writestr(zipfile.ZipInfo('mimetype'), 'application/epub+zip', compress_type=zipfile.ZIP_STORED)
        z.writestr('META-INF/container.xml', '<?xml version="1.0"?><container version="1.0"/>')
        z.writestr('OEBPS/ch1.xhtml', '<html><body><img src="images/p1.jpg"/></body></html>')
        z.writestr('OEBPS/images/p1.jpg', fake_page(1, 400, 600))
        if not strict:
            z.writestr('mimetype', 'application/epub+zip')
    return buf.getvalue()


EPUBS = {
    'strict': (_epub_bytes(True), 'application/octet-stream'),
    'loose': (_epub_bytes(False), 'application/epub+zip'),
}


@upstream.get('/opds/v1.2/epub/{how}/{kind}')
def _epub(how: str, kind: str, request: Request):
    body, media = EPUBS[kind]
    rng = request.headers.get('range')
    if how != 'ranged' or not rng:
        return Response(body, media_type=media)
    first, _, last = rng.partition('=')[2].partition('-')
    lo = int(first)
    hi = int(last) if last else len(body) - 1
    if lo >= len(body) or lo > hi:
        return Response(status_code=416, headers={'content-range': f'bytes */{len(body)}'})
    hi = min(hi, len(body) - 1)
    return Response(
        body[lo : hi + 1],
        status_code=206,
        media_type=media,
        headers={'content-range': f'bytes {lo}-{hi}/{len(body)}'},
    )


BROKEN_URL = 'http://[broken/'
BROKEN_HREF_FEED = FEED.replace(
    '<entry><title>Vol 1</title>',
    '<entry><title>Vol 0</title><link rel="http://opds-spec.org/acquisition" '
    'type="application/vnd.comicbook+zip" href="http://[broken/"/></entry><entry><title>Vol 1</title>',
)


SEAL_KEY = 'SealTest42key'


@upstream.get('/api/opds/{key}/feed')
def _kavita_like_feed(key: str):
    if key != SEAL_KEY:
        return Response('unknown key', status_code=401)
    body = f"""<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
 <title>Kavita-like</title>
 <icon>/api/opds/{key}/favicon</icon>
 <link rel="self" type="application/atom+xml;profile=opds-catalog" href="/api/opds/{key}/feed"/>
 <link rel="search" type="application/opensearchdescription+xml" href="/api/opds/{key}/search"/>
 <entry><title>Shelf</title>
  <link rel="subsection" type="application/atom+xml;profile=opds-catalog" href="/api/opds/{key}/feed?shelf=1"/>
 </entry>
 <entry><title>Vol 1</title>
  <link rel="http://opds-spec.org/image" type="image/jpeg" href="/api/opds/{key}/image?seriesId=1&amp;apiKey={key}"/>
  <link rel="http://opds-spec.org/acquisition" type="application/vnd.comicbook+zip"
        href="/api/opds/{key}/series/1/volume/2/chapter/3/download/x.cbz"/>
 </entry>
</feed>"""
    return Response(body, media_type='application/atom+xml;profile=opds-catalog')


KAVITA_STREAM: dict = {'pages': 6, 'fetched': [], 'saved': [], 'lag': 0.0, 'gate': threading.Event()}
KAVITA_STREAM['gate'].set()


@upstream.get('/api/opds/{key}/image')
async def _kavita_stream(
    key: str, request: Request, chapterId: int = 0, pageNumber: int = 0, saveProgress: bool = True
):
    if key != SEAL_KEY:
        return Response('unknown key', status_code=401)
    if pageNumber < 0:
        return Response('negative page', status_code=400)
    agent = request.headers.get('user-agent', '')
    KAVITA_STREAM['fetched'].append((chapterId, pageNumber, agent))
    total = KAVITA_STREAM['pages']
    blob = fake_page(min(pageNumber, total - 1))
    if not agent.lower().startswith('panels') or not saveProgress:
        offset = 1 if agent.lower().startswith('koreader') and total - pageNumber < 2 else 0
        delay = KAVITA_STREAM['lag'] * max(0, total - pageNumber)
        await asyncio.to_thread(KAVITA_STREAM['gate'].wait, 30)
        await asyncio.sleep(delay)
        KAVITA_STREAM['saved'].append((chapterId, pageNumber + offset))
    return Response(blob, media_type='image/jpeg')


@upstream.get('/api/opds/{key}/series/{sid}')
def _kavita_series(key: str, sid: int, pageNumber: int = 1):
    if key != SEAL_KEY:
        return Response('unknown key', status_code=401)
    entries = ''.join(
        f'<entry><title>Chapter {ch}</title>'
        f'<link rel="http://opds-spec.org/image" type="image/png" href="/api/image/chapter-cover?chapterId={ch}'
        f'&amp;apiKey={key}"/>'
        f'<link rel="{PSE_REL}" type="image/jpeg" p5:count="{KAVITA_STREAM["pages"]}" '
        f'p5:lastRead="{([n for c, n in KAVITA_STREAM["saved"] if c == ch] or [0])[-1]}" '
        f'href="/api/opds/{key}/image?libraryId=1&amp;seriesId={sid}&amp;volumeId=3&amp;chapterId={ch}'
        '&amp;pageNumber={pageNumber}"/></entry>'
        for ch in (41, 42)
    )
    body = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<feed xmlns="http://www.w3.org/2005/Atom" xmlns:p5="http://vaemendis.net/opds-pse/ns">'
        f'<title>Series {sid}, page {pageNumber}</title>'
        '<author><name>Kavita</name><uri>https://kavitareader.com</uri></author>'
        f'<link rel="self" type="application/atom+xml;profile=opds-catalog" href="/api/opds/{key}/series/{sid}"/>'
        f'{entries}</feed>'
    )
    return Response(body, media_type='application/atom+xml;profile=opds-catalog')


@upstream.get('/api/opds/{key}/series/{sid}/volume/{vid}/chapter/{cid}/download/{name}')
def _kavita_download(key: str):
    if key != SEAL_KEY:
        return Response('unknown key', status_code=401)
    return Response(_cbz_bytes(1), media_type='application/zip')


@upstream.get('/api/opds/{key}/odd/{shape}')
def _kavita_odd(key: str, shape: str):
    feed = _kavita_like_feed(key).body.decode()
    keyed = json.dumps({'links': [{'href': f'/api/opds/{key}/feed'}]})
    body, media = {
        'html': (feed, 'text/html; charset=utf-8'),
        'utf16': (feed.replace('encoding="utf-8"', 'encoding="utf-16"').encode('utf-16'), 'application/atom+xml'),
        'broken': (keyed[:-2], 'application/opds+json'),
        'utf16-json': (keyed.encode('utf-16'), 'application/octet-stream'),
        'very-deep': ('[' * 200000 + ']' * 200000, 'application/json'),
    }[shape]
    return Response(body, media_type=media)


KOMGA = 'http://127.0.0.1:8899/komga/opds/v1.2'
KOMGA_SIGNED = '<author><name>Komga</name><uri>https://github.com/gotson/komga</uri></author>'
KOMGA_AUTH = 'Basic Zm9vOmJhcg=='
KOMGA_SEEN: dict = {'pages': [], 'files': 0, 'api': [], 'progress': [], 'series': []}


def _komga_feed(title: str, body: str) -> Response:
    return Response(
        '<?xml version="1.0" encoding="utf-8"?>'
        '<feed xmlns="http://www.w3.org/2005/Atom" xmlns:pse="http://vaemendis.net/opds-pse/ns">'
        f'<id>x</id><title>{title}</title>{KOMGA_SIGNED}{body}</feed>',
        media_type='application/atom+xml;profile=opds-catalog;charset=UTF-8',
    )


def _komga_book(bid: str, tail: str = '') -> str:
    read = [p['page'] for b, p, _ in KOMGA_SEEN['progress'] if b == bid]
    last = f' pse:lastRead="{read[-1]}"' if read else ''
    book = f'{KOMGA}/books/{bid}'
    return (
        f'<entry><title>Komga Series v{bid[-1]}</title><id>{bid}</id>'
        '<author><name>A Writer</name></author>'
        f'<link rel="http://opds-spec.org/image/thumbnail" type="image/jpeg" href="{book}/thumbnail/small"/>'
        f'<link rel="http://opds-spec.org/acquisition" type="application/zip" href="{book}/file/v.cbz"/>'
        f'<link rel="{PSE_REL}" type="image/jpeg" pse:count="6"{last} href="{book}/pages/{{pageNumber}}{tail}"/>'
        '</entry>'
    )


@upstream.get('/komga/opds/v1.2/catalog')
def _komga_catalog():
    nav = 'application/atom+xml;profile=opds-catalog;kind=navigation'
    return _komga_feed(
        'Komga OPDS catalog',
        f'<link rel="self" type="{nav}" href="{KOMGA}/catalog"/><link rel="start" type="{nav}" href="{KOMGA}/catalog"/>'
        f'<link rel="search" type="application/opensearchdescription+xml" href="{KOMGA}/search"/>'
        f'<entry><title>Komga Series</title><id>0S1</id>'
        f'<link rel="subsection" type="{nav}" href="{KOMGA}/series/0S1"/></entry>'
        f'<entry><title>Latest books</title><id>latest</id>'
        f'<link rel="subsection" type="{nav}" href="{KOMGA}/books/latest"/></entry>',
    )


@upstream.get('/komga/opds/v1.2/series/{sid}')
def _komga_series(sid: str, page: int = 0):
    KOMGA_SEEN['series'].append((sid, page))
    acq = 'application/atom+xml;profile=opds-catalog;kind=acquisition'
    paging = f'<link rel="next" type="{acq}" href="{KOMGA}/series/{sid}?page=1"/>' if page == 0 else ''
    books = _komga_book('0B1') + _komga_book('0B2', '?convert=jpeg') if page == 0 else _komga_book('0B3')
    return _komga_feed(
        f'Komga Series, page {page}', f'<link rel="self" type="{acq}" href="{KOMGA}/series/{sid}"/>{paging}{books}'
    )


@upstream.get('/komga/opds/v1.2/books/latest')
def _komga_latest():
    return _komga_feed('Latest books', _komga_book('0B1'))


@upstream.get('/komga/opds/v1.2/books/{bid}/pages/{n}')
def _komga_page(bid: str, n: int, request: Request):
    KOMGA_SEEN['pages'].append((bid, n, request.url.query))
    return Response(fake_page(n % 3), media_type='image/jpeg')


@upstream.get('/komga/opds/v1.2/books/{bid}/file/{name}')
def _komga_file(bid: str, name: str):  # noqa: ARG001
    KOMGA_SEEN['files'] += 1
    return Response(_cbz_bytes(1), media_type='application/zip')


@upstream.get('/komga/opds/v1.2/books/{bid}/{segment}/{name}')
def _komga_matrix(bid: str, segment: str, name: str):
    if segment.partition(';')[0] != 'file':
        return Response(status_code=404)
    return _komga_file(bid, name)


def _komga_denied() -> Response:
    return Response('denied', status_code=401, headers={'www-authenticate': 'Basic realm="Realm"'})


@upstream.get('/komga/api/v1/books/{bid}')
def _komga_api_book(bid: str, authorization: str = Header(default='')):
    KOMGA_SEEN['api'].append(('book', bid))
    if authorization != KOMGA_AUTH:
        return _komga_denied()
    if bid == '0FEED':
        return _komga_catalog()
    book = {'id': bid, 'seriesId': '0S1', 'seriesTitle': 'Komga Series', 'name': f'Komga Series v{bid[-1]}'}
    return Response(json.dumps(book), media_type='application/json')


@upstream.patch('/komga/api/v1/books/{bid}/read-progress')
async def _komga_api_progress(bid: str, request: Request, authorization: str = Header(default='')):
    KOMGA_SEEN['api'].append(('progress', bid))
    if authorization != KOMGA_AUTH:
        return _komga_denied()
    if bid == '0FAIL':
        return Response('Komga is starting up', status_code=503)
    if bid == '0PROXY':
        return Response(status_code=407, headers={'proxy-authenticate': 'Basic realm="proxy"'})
    if request.headers.get('content-type') != 'application/json':
        return Response(status_code=415)
    KOMGA_SEEN['progress'].append((bid, json.loads(await request.body()), authorization))
    return Response(status_code=204)


@upstream.get('/komga/api/v1/series/{sid}/thumbnail')
def _komga_api_series_cover(sid: str, authorization: str = Header(default='')):
    KOMGA_SEEN['api'].append(('cover', sid))
    if authorization != KOMGA_AUTH:
        return _komga_denied()
    return Response(fake_colour_page(300, 450), media_type='image/jpeg')


LONG_JSON = json.dumps(
    {'metadata': {'title': 'Long', 'description': 'x' * 8000}, 'links': [{'href': f'/api/opds/{SEAL_KEY}/feed'}]}
)


@upstream.get('/opds/v1.2/long-json')
def _long_json():
    return Response(LONG_JSON, media_type='application/opds+json')


GUARDED_PAGE = {'hits': 0}


@upstream.get('/opds/v1.2/guarded-page')
def _guarded_page(authorization: str = Header(default='')):
    GUARDED_PAGE['hits'] += 1
    if authorization != 'Basic Zm9vOmJhcg==':
        return Response('denied', status_code=401, headers={'www-authenticate': 'Basic realm="Komga"'})
    return Response(fake_page(4), media_type='image/jpeg')


@upstream.get('/opds/v1.2/untyped/{shape}/{kind}')
def _untyped(shape: str, kind: str):
    body = {'atom': FEED, 'bom': '﻿' + FEED, 'json': json.dumps(FEED_V2), 'json-array': json.dumps([FEED_V2])}[shape]
    media = {'plain': 'text/plain', 'octet': 'application/octet-stream', 'none': None}[kind]
    return Response(body, media_type=media)


@upstream.get('/opds/v1.2/osd-as-xml')
def _osd_as_xml():
    body = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<OpenSearchDescription xmlns="http://a9.com/-/spec/opensearch/1.1/">'
        '<Url type="application/atom+xml" template="/opds/v1.2/search?query={searchTerms}"/>'
        '</OpenSearchDescription>'
    )
    return Response(body, media_type='application/xml')


@upstream.get('/opds/v1.2/hostile')
def _hostile():
    body = FEED.replace(
        '<entry><title>Vol 1</title>',
        '<entry><title>Trap</title><link rel="subsection" type="application/atom+xml;profile=opds-catalog" '
        'href="javascript:alert(document.domain)"/></entry>'
        '<entry><title>Trap 2</title><link rel="subsection" type="application/atom+xml;profile=opds-catalog" '
        'href="data:text/html,&lt;script&gt;alert(1)&lt;/script&gt;"/></entry>'
        '<entry><title>Vol 1</title>',
    )
    return Response(body, media_type='application/atom+xml;profile=opds-catalog')


MOVED_FEED = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
 <title>Moved</title>
 <entry><title>Relative shelf</title>
  <link rel="subsection" type="application/atom+xml;profile=opds-catalog" href="r/0/2"/>
 </entry>
</feed>"""


@upstream.get('/opds/v1.2/moved')
def _moved():
    return Response(status_code=301, headers={'location': '/opds/v1.2/moved/'})


@upstream.get('/opds/v1.2/moved/')
def _moved_here():
    return Response(MOVED_FEED, media_type='application/atom+xml;profile=opds-catalog')


@upstream.get('/opds/v1.2/moved/search.xml')
def _moved_osd():
    body = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<OpenSearchDescription xmlns="http://a9.com/-/spec/opensearch/1.1/">'
        '<Url type="application/atom+xml" template="found?q={searchTerms}"/></OpenSearchDescription>'
    )
    return Response(body, media_type='application/opensearchdescription+xml')


@upstream.get('/opds/v1.2/moved/found')
def _moved_found(q: str = ''):
    return Response(
        MOVED_FEED.replace('<title>Moved</title>', f'<title>found:{q}</title>'), media_type='application/atom+xml'
    )


@upstream.get('/opds/v1.2/moved-search')
def _moved_search():
    return Response(status_code=302, headers={'location': '/opds/v1.2/moved/search.xml'})


@upstream.get('/opds/v1.2/proxyauth')
def _proxy_auth():
    return Response('who are you', status_code=407, headers={'proxy-authenticate': 'Basic realm="corp"'})


@upstream.get('/opds/v1.2/badhref')
def _bad_href():
    return Response(BROKEN_HREF_FEED, media_type='application/atom+xml;profile=opds-catalog')


@upstream.get('/opds/v1.2/badosd')
def _bad_osd():
    body = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<OpenSearchDescription xmlns="http://a9.com/-/spec/opensearch/1.1/">'
        '<Url type="application/atom+xml" template="http://[x/?q={searchTerms}"/></OpenSearchDescription>'
    )
    return Response(body, media_type='application/opensearchdescription+xml')


@upstream.get('/opds/v1.2/badgzip.{kind}')
def _bad_gzip(kind: str):
    media = {'xml': 'application/atom+xml', 'jpg': 'image/jpeg', 'cbz': 'application/vnd.comicbook+zip'}[kind]
    return Response(b'plainly not gzip', media_type=media, headers={'content-encoding': 'gzip'})


@upstream.get('/opds/v1.2/upstream500')
def _upstream_500():
    return Response(status_code=503)


@upstream.get('/opds/v1.2/bad-location')
def _bad_location():
    return Response(status_code=302, headers={'location': 'http://[::1/'})


@upstream.get('/opds/v1.2/deep-json')
def _deep_json():
    return Response('{"links":' * 3000 + '[]' + '}' * 3000, media_type='application/opds+json')


@upstream.get('/opds/v1.2/form-search')
def _form_search():
    return Response(
        '<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"><title>Form search</title>'
        '<link rel="search" type="application/atom+xml" href="/opds/v1.2/series{?search}"/></feed>',
        media_type='application/atom+xml',
    )


class _Escaped:
    status_code = 500

    def __init__(self, exc: Exception) -> None:
        self.text = f'{type(exc).__name__} escaped the route'
        self.headers: dict[str, str] = {}


async def _get(c, url: str, **kw):
    return await _send(c, 'GET', url, **kw)


async def _send(c, method: str, url: str, **kw):
    try:
        return await c.request(method, url, **kw)
    except Exception as exc:
        return _Escaped(exc)


def start_upstream() -> uvicorn.Server:
    config = uvicorn.Config(upstream, host='127.0.0.1', port=8899, log_level='warning')
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(80):
        if server.started:
            return server
        time.sleep(0.1)
    raise RuntimeError('fake upstream did not start')


def grey_levels(blob: bytes) -> tuple[int, int, int]:
    im = pyvips.Image.new_from_buffer(blob, '')
    arr = np.ndarray(buffer=im.write_to_memory(), dtype=np.uint8, shape=(im.height, im.width))
    return im.width, im.height, len(np.unique(arr))


def describe(blob: bytes) -> tuple[int, int, int, float]:
    im = pyvips.Image.new_from_buffer(blob, '')
    chroma = float(im.colourspace('lch')[1].avg()) if im.bands >= 3 else 0.0
    return im.width, im.height, im.bands, chroma


def screentone_page(w: int = 2400, h: int = 3200, cell: int = 2) -> bytes:
    a = np.full((h, w), 255, np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    tone = (((xx // cell + yy // cell) % 2) * 255).astype(np.uint8)
    a[200 : h - 600, 150 : w - 150] = tone[200 : h - 600, 150 : w - 150]
    a[h - 500 : h - 400, 150 : w - 150] = 128
    a[h - 300 : h - 240, 200 : w - 200] = 0
    return pyvips.Image.new_from_memory(a.tobytes(), w, h, 1, 'uchar').jpegsave_buffer(Q=94)


def smooth_page(w: int = 1500, h: int = 2000) -> bytes:
    a = np.full((h, w), 255, np.uint8)
    a[300 : h - 300, 200 : w - 200] = 90
    a[800:860, 250 : w - 250] = 0
    return pyvips.Image.new_from_memory(a.tobytes(), w, h, 1, 'uchar').jpegsave_buffer(Q=94)


def low_freq_modulation(blob: bytes, y0f: float, y1f: float) -> float:
    im = pyvips.Image.new_from_buffer(blob, '')
    a = np.ndarray(buffer=im.write_to_memory(), dtype=np.uint8, shape=(im.height, im.width)).astype(np.float32)
    band = a[
        int(im.height * y0f) : int(im.height * y1f),
        int(im.width * 0.18) : int(im.width * 0.82),
    ]
    bh, bw = band.shape[0] // 16 * 16, band.shape[1] // 16 * 16
    blocks = band[:bh, :bw].reshape(bh // 16, 16, bw // 16, 16).mean(axis=(1, 3))
    return float(blocks.std())


def _refusal(p: profiles.Profile) -> str:
    try:
        profiles.validate(p)
    except ValueError as exc:
        return str(exc)
    return ''


def check_descreen() -> None:
    clara = profiles.PROFILES['kobo-clara-hd-2e-bw']
    on = dataclasses.replace(clara, autocrop=False, descreen='always')
    off = dataclasses.replace(clara, autocrop=False, descreen='none')

    toned = screentone_page()
    blob_on, _ = pipeline.render_page(toned, on)
    blob_off, _ = pipeline.render_page(toned, off)
    m_on = low_freq_modulation(blob_on, 0.15, 0.60)
    m_off = low_freq_modulation(blob_off, 0.15, 0.60)
    check(
        'FFT descreen reduces moire on aliased screentone',
        m_on < m_off * 0.85,
        f'none={m_off:.3f} fft={m_on:.3f}',
    )

    shallow = screentone_page(w=1170, h=1536, cell=2)
    check(
        'descreen is inert when nothing can alias',
        pipeline.render_page(shallow, on)[0] == pipeline.render_page(shallow, off)[0],
        'scale 0.92: no aliasing, so no notch',
    )

    smooth = smooth_page()
    check(
        'a page with no screentone is byte-identical',
        pipeline.render_page(smooth, on)[0] == pipeline.render_page(smooth, off)[0],
    )

    capped = dataclasses.replace(on, descreen_max_megapixels=0.5)
    check(
        'descreen is skipped above descreen_max_megapixels',
        pipeline.render_page(toned, capped)[0] == blob_off,
    )

    real_descreen = pipeline.descreen
    upright = dataclasses.replace(on, rotate_wide=False)
    for label, (w, h), box in (('1xN', (1, 4000), None), ('Nx1', (4000, 1), None), ('tiny', (3, 3), 1)):
        tiny = pyvips.Image.new_from_memory(np.full((h, w), 200, np.uint8).tobytes(), w, h, 1, 'uchar').pngsave_buffer()
        seen = []

        def spy(im, p, scale, seen=seen):
            seen.append((im.width, im.height))
            return real_descreen(im, p, scale)

        pipeline.descreen = spy
        try:
            pipeline.render_page(tiny, upright, max_width=box)
            check(f'descreen survives a {label} source', True)
        except Exception as exc:
            check(f'descreen survives a {label} source', False, f'{type(exc).__name__}: {exc}')
        finally:
            pipeline.descreen = real_descreen
        check(f'premise: descreen is handed the {label} source itself', seen == [(w, h)], f'{seen}')

    said = _refusal(dataclasses.replace(clara, descreen=0.30))
    check('descreen=0.30 (the old pre-blur form) is rejected', 'descreen' in said, said[:64] or 'accepted')


def diagonal_colour_page(w: int = 1600, h: int = 2200, axis: str = 'diagonal') -> bytes:
    rgb = np.full((h, w, 3), 235, np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    rgb[150 : h // 3, 150 : w - 150] = (200, 60, 60)
    rgb[h // 3 : 2 * h // 3, 150 : w - 150] = (60, 110, 200)
    grating = ((xx + yy) % 2) if axis == 'diagonal' else (xx % 2)
    mask = np.zeros((h, w), bool)
    band = slice(2 * h // 3 + 40, h - 80)
    mask[band, 150 : w - 150] = grating.astype(bool)[band, 150 : w - 150]
    rgb[mask] = (30, 170, 90)
    return pyvips.Image.new_from_memory(rgb.tobytes(), w, h, 3, 'uchar').jpegsave_buffer(Q=96)


def wedge_energy(blob: bytes, centre: float, tol: float = 12.0, fmin: float = 0.30) -> float:
    im = pyvips.Image.new_from_buffer(blob, '')
    if im.bands > 1:
        im = im.colourspace('b-w')
    a = np.ndarray(buffer=im.write_to_memory(), dtype=np.uint8, shape=(im.height, im.width)).astype(np.float32)
    spec = np.abs(np.fft.rfft2(a))
    fy = np.fft.fftfreq(a.shape[0])[:, None]
    fx = np.fft.rfftfreq(a.shape[1])[None, :]
    sel = (fy**2 + fx**2) >= fmin**2
    ang = np.rad2deg(np.arctan2(fy, fx)) % 360.0
    near = np.zeros(spec.shape, bool)
    for c in (centre, (centre + 180.0) % 360.0):
        lo, hi = (c - tol) % 360.0, (c + tol) % 360.0
        near |= (ang >= lo) | (ang <= hi) if lo > hi else (ang >= lo) & (ang <= hi)
    sel &= near
    return float(spec[sel].mean()) if sel.any() else 0.0


def plain_page(w: int, h: int) -> bytes:
    a = np.full((h, w), 235, np.uint8)
    a[h // 6 : h - h // 6, w // 8 : w - w // 8] = 150
    a[h // 3 : h // 3 + max(2, h // 40), w // 6 : w - w // 6] = 20
    return pyvips.Image.new_from_memory(a.tobytes(), w, h, 1, 'uchar').pngsave_buffer()


def check_fit_and_upscale() -> None:
    clara = dataclasses.replace(profiles.PROFILES['kobo-clara-hd-2e-bw'], autocrop=False)
    tw, th = clara.width, clara.height

    for label, (w, h) in (
        ('a little larger than panel', (1170, 1536)),
        ('much smaller', (600, 800)),
        ('larger than panel', (2400, 3200)),
        ('very wide aspect', (1600, 1000)),
        ('very tall aspect', (900, 3000)),
    ):
        blob, _ = pipeline.render_page(plain_page(w, h), clara)
        im = pyvips.Image.new_from_buffer(blob, '')
        check(
            f'{label} lands on the panel box',
            (im.width, im.height) == (tw, th),
            f'{w}x{h} -> {im.width}x{im.height}, wanted {tw}x{th}',
        )

    blob, _ = pipeline.render_page(plain_page(1170, 1536), clara, max_width=800)
    im = pyvips.Image.new_from_buffer(blob, '')
    check(
        'a client-narrowed box is still exact',
        (im.width, im.height) == (800, round(800 * clara.aspect)),
        f'{im.width}x{im.height}',
    )

    capped = dataclasses.replace(clara, upscale_max=1.2)
    blob, _ = pipeline.render_page(plain_page(600, 800), capped)
    im = pyvips.Image.new_from_buffer(blob, '')
    inner = np.ndarray(buffer=im.write_to_memory(), dtype=np.uint8, shape=(im.height, im.width))
    ink = np.flatnonzero((inner < 200).any(axis=0))
    band = int(ink[-1] - ink[0] + 1) if len(ink) else 0
    want = round((600 - 2 * (600 // 8)) * 1.2)
    check(
        'a capped page is letterboxed, not blown up',
        abs(band - want) <= 4,
        f'its grey band is {band}px wide, {want} at the cap',
    )

    loose = dataclasses.replace(clara, fit='none', upscale='none')
    blob, _ = pipeline.render_page(plain_page(600, 800), loose)
    im = pyvips.Image.new_from_buffer(blob, '')
    check(
        'fit=none, upscale=none ships the source size',
        (im.width, im.height) == (600, 800),
        f'{im.width}x{im.height}',
    )

    for field, bad in (
        ('fit', 'letterbox'),
        ('fit', 'width'),
        ('colour_pad', 'grey'),
        ('upscale', 'always'),
        ('upscale_kernel', 'bilinear'),
        ('upscale_max', 99.0),
    ):
        said = _refusal(dataclasses.replace(clara, **{field: bad}))
        check(f'{field}={bad!r} rejected', field in said, said[:52] or 'accepted')


def check_dither_ties() -> None:
    for index in range(16):
        flat = np.full((256, 256), index * 17, np.uint8)
        out = pipeline._quantise16(flat, 'bayer')
        check(
            f'quantiser leaves rung {index} ({index * 17}) flat',
            len(np.unique(out)) == 1 and int(out[0, 0]) == index,
            f'{len(np.unique(out))} indices: {sorted(int(v) for v in np.unique(out))[:4]}',
        )

    mid = pipeline._quantise16(np.full((400, 400), 127, np.uint8), 'bayer')
    check('a value between rungs still dithers', len(np.unique(mid)) > 1, f'{len(np.unique(mid))} indices')

    noise = np.random.default_rng(12).integers(0, 256, (515, 509), dtype=np.uint8)
    yy, xx = np.mgrid[0:515, 0:509]
    n = pipeline._BAYER_N
    t = pipeline._BAYER[yy % n, xx % n]
    want = np.clip(np.rint((noise.astype(np.float32) + (t - 0.5) * 17.0) / 17.0), 0, 15).astype(np.uint8)
    combos = np.unique(((yy % n) * n + xx % n) * 256 + noise).size
    check('premise: the fixture holds every level in every Bayer cell', combos == n * n * 256, f'{combos}')
    got = pipeline._quantise16(noise, 'bayer')
    check(
        'the dither is the Bayer threshold for every level in every cell, on a page no multiple of the cell',
        np.array_equal(got, want),
        f'{int((got != want).sum())} pixels differ',
    )

    levels = np.tile(np.arange(256, dtype=np.uint8), (1203, 4))[:, :907]
    ramp = pyvips.Image.new_from_memory(np.ascontiguousarray(levels).tobytes(), 907, 1203, 1, 'uchar')
    shipped = profiles.PROFILES['kobo-clara-hd-2e-bw']
    tones = (
        ('the shipped', shipped),
        ('a steep', dataclasses.replace(shipped, black=30, white=200, gamma=1.6)),
        ('a linear', dataclasses.replace(shipped, black=0, white=255, gamma=1.0)),
    )
    for label, prof in tones:
        direct = pipeline._tone(ramp.cast('float'), prof, 255.0)
        tabled = ramp.maplut(pipeline._tone_lut(prof))
        a = np.ndarray(buffer=direct.write_to_memory(), dtype=np.float32, shape=(1203, 907))
        b = np.ndarray(buffer=tabled.write_to_memory(), dtype=np.float32, shape=(1203, 907))
        check(
            f'{label} tone table gives every pixel of every level exactly what the tone curve gives it',
            np.array_equal(a, b),
            f'{int((a != b).sum())} pixels differ, largest by {float(np.abs(a - b).max()):.2e}',
        )

    clara = dataclasses.replace(profiles.PROFILES['kobo-clara-hd-2e-bw'], autocrop=False)
    for level in (255, 0):
        page = pyvips.Image.new_from_memory(
            np.full((1600, 1103), level, np.uint8).tobytes(), 1103, 1600, 1, 'uchar'
        ).pngsave_buffer()
        blob, _ = pipeline.render_page(page, clara)
        im = pyvips.Image.new_from_buffer(blob, '')
        a = np.ndarray(buffer=im.write_to_memory(), dtype=np.uint8, shape=(im.height, im.width))
        check(
            f'a uniform page at {level} renders flat end to end',
            len(np.unique(a)) == 1,
            f'{len(np.unique(a))} levels: {sorted(int(v) for v in np.unique(a))[:4]}',
        )


def check_path_awareness() -> None:
    clara = dataclasses.replace(profiles.PROFILES['kobo-clara-hd-2e-bw'], autocrop=False)
    toned = screentone_page()

    m_on, _ = pipeline.render_page(toned, dataclasses.replace(clara, descreen='mono'))
    m_off, _ = pipeline.render_page(toned, dataclasses.replace(clara, descreen='none'))
    check('descreen=mono runs on the mono path', m_on != m_off)

    colour = dataclasses.replace(profiles.PROFILES['kobo-clara-colour'], autocrop=False, auto_mono=False)
    big_colour = fake_colour_page(2400, 3200)
    c_mono, _ = pipeline.render_page(big_colour, dataclasses.replace(colour, descreen='mono'))
    c_none, _ = pipeline.render_page(big_colour, dataclasses.replace(colour, descreen='none'))
    check('descreen=mono leaves the colour path alone', c_mono == c_none)

    c_all, _ = pipeline.render_page(big_colour, dataclasses.replace(colour, descreen='always'))
    check('descreen=always reaches the colour path', c_all != c_none)

    check(
        'panel is declared on every kaleido profile',
        all(q.panel == 'kaleido' for q in profiles.PROFILES.values() if q.is_colour),
    )
    said = _refusal(dataclasses.replace(clara, panel='eink'))
    check("panel='eink' rejected", 'panel' in said, said[:48] or 'accepted')


def check_mask_cache_and_padding() -> None:
    pipeline._diagonal_attenuation.cache_clear()
    scribe = dataclasses.replace(profiles.PROFILES['kindle-scribe-colorsoft'], autocrop=False, auto_mono=False)
    page = fake_colour_page(2400, 3200)
    for _ in range(3):
        pipeline.render_page(page, scribe)
    info = pipeline._diagonal_attenuation.cache_info()
    check(
        'the defringe mask is built once for a whole volume',
        info.misses == 1 and info.hits >= 2,
        f'{info.misses} miss(es), {info.hits} hit(s)',
    )

    strip = _strip_profile('kindle-scribe-colorsoft-webtoon')
    heights = (700, 1300, 1900, strip.height)
    check(
        'premise: those page heights pad to four different lengths on their own',
        len({pipeline._next_fast_len(h) for h in heights}) == 4,
        f'{sorted({pipeline._next_fast_len(h) for h in heights})}',
    )
    pipeline._diagonal_attenuation.cache_clear()
    for rows in heights:
        tile = np.full((rows, strip.width, 3), (200, 120, 60), np.uint8)
        tile[rows // 4 : rows // 2, strip.width // 4 : strip.width // 2] = (40, 90, 200)
        cbz._render(('tile', 1, 'x.png', tile, (None, None), 'top'), strip)
    info = pipeline._diagonal_attenuation.cache_info()
    check(
        'a webtoon of short pages builds one defringe mask, not one for every height',
        info.misses == 1 and info.hits == len(heights) - 1,
        f'{info.misses} miss(es), {info.hits} hit(s)',
    )

    n = 1875
    check('premise: the padding produces an odd length', pipeline._next_fast_len(n) == n and n % 2 == 1)
    mask = pipeline._diagonal_attenuation(
        n, n, scribe.defringe_angle, scribe.defringe_tolerance, scribe.defringe_min_freq, scribe.defringe_strength
    )
    corner = mask[: n // 2 + 1, : n // 2 + 1]
    check(
        'on a square grid of odd length the defringe mask is symmetric about its diagonal',
        mask.shape == (n, n // 2 + 1) and np.allclose(corner, corner.T, atol=1e-5),
        f'shape {mask.shape}, off by up to {float(np.abs(corner - corner.T).max()):.2e}',
    )
    floor = 0.1499
    check(
        'premise: at that floor a width of n and of n - 1 leave out different column counts',
        math.ceil(floor * n) != math.ceil(floor * (n - 1)),
    )
    flat = np.ones((n, n // 2 + 1), np.float32)
    found = pipeline._find_peaks(flat, 1, floor, n, profiles.PROFILES['kobo-clara-hd-2e-bw'])
    rows_out, cols_out = int((flat[: n // 2, 0] == 0).sum()), int((flat[0] == 0).sum())
    check(
        "descreen's peak search leaves out a square round DC on a square grid of odd length",
        not found and rows_out == cols_out,
        f'{rows_out} rows by {cols_out} columns, {len(found)} peak(s)',
    )


def check_unsharp_scaling() -> None:
    scribe = dataclasses.replace(profiles.PROFILES['kindle-scribe-3'], autocrop=False)
    small = fake_page(0, 1170, 1536)
    big = plain_page(2400, 3200)

    def blurred(page) -> list:
        blurs: list = []

        def recording(self, sigma, **kwargs):
            blurs.append(sigma)
            return pyvips.Operation.call('gaussblur', self, sigma, **kwargs)

        with mock.patch.object(pyvips.Image, 'gaussblur', recording, create=True):
            pipeline.render_page(page, scribe)
        return blurs

    factor = min(scribe.width / 1170, scribe.height / 1536)
    up = blurred(small)
    check(
        'an enlarged page is sharpened at the enlarged scale',
        1.0 < factor < scribe.upscale_max and len(up) == 1 and math.isclose(up[0], scribe.usm_sigma * factor),
        f'enlarged x{factor:.3f}, blurred at {up}, tuned radius {scribe.usm_sigma}',
    )
    down = blurred(big)
    check('a downscaled page is sharpened at the tuned radius', down == [scribe.usm_sigma], f'blurred at {down}')


def check_defringe() -> None:
    scribe = dataclasses.replace(
        profiles.PROFILES['kindle-scribe-colorsoft'],
        autocrop=False,
        auto_mono=False,
        descreen='none',
    )
    off = dataclasses.replace(scribe, defringe='none')

    diag = diagonal_colour_page(axis='diagonal')
    on_blob, _ = pipeline.render_page(diag, scribe)
    off_blob, _ = pipeline.render_page(diag, off)

    d_on, d_off = wedge_energy(on_blob, 135.0), wedge_energy(off_blob, 135.0)
    axial = diagonal_colour_page(axis='axial')
    a_on, a_off = (wedge_energy(pipeline.render_page(axial, q)[0], 0.0) for q in (scribe, off))
    check(
        'defringe cuts diagonal high frequencies',
        d_on < d_off * 0.75,
        f'diag {d_off:.0f} -> {d_on:.0f}',
    )
    check(
        'defringe leaves axial frequencies alone',
        abs(a_on - a_off) < a_off * 0.05,
        f'axial {a_off:.0f} -> {a_on:.0f}',
    )
    check(
        'defringe does not balloon the page',
        len(on_blob) < len(off_blob) * 1.35,
        f'{len(off_blob) / 1024:.1f} kB -> {len(on_blob) / 1024:.1f} kB',
    )

    check(
        'mono profiles have defringe off',
        all(q.defringe == 'none' for q in profiles.PROFILES.values() if not q.is_colour),
    )
    check(
        'Kaleido profiles have defringe on',
        all(q.defringe == 'diagonal' for q in profiles.PROFILES.values() if q.is_colour),
    )
    tiny = pyvips.Image.new_from_memory(np.full((4, 4, 3), 180, np.uint8).tobytes(), 4, 4, 3, 'uchar').pngsave_buffer()
    unpadded = dataclasses.replace(scribe, fit='none', upscale='none')
    real_defringe = pipeline.defringe
    seen = []

    def spy(plane, p, *args):
        seen.append((plane.width, plane.height))
        return real_defringe(plane, p, *args)

    pipeline.defringe = spy
    try:
        pipeline.render_page(tiny, unpadded)
        check('defringe survives a tiny colour source', True)
    except Exception as exc:
        check('defringe survives a tiny colour source', False, f'{type(exc).__name__}: {exc}')
    finally:
        pipeline.defringe = real_defringe
    check('premise: defringe is handed the tiny source itself', seen == [(4, 4)], f'{seen}')


async def check_upstream_ca() -> None:
    from inksetter.opds import upstream as _up

    tree = ast.parse(inspect.getsource(_up))
    values = [
        kw.value for node in ast.walk(tree) if isinstance(node, ast.Call) for kw in node.keywords if kw.arg == 'verify'
    ]
    passed = [v.value for v in values if isinstance(v, ast.Constant)]
    check(
        'every client passes verify=False',
        len(values) == 2 and passed == [False, False],
        f'{len(values)} verify= argument(s), values {passed}',
    )

    client = _up.Client()
    await client.start()
    try:
        ctx = client.raw._transport._pool._ssl_context
        check(
            'the live client does not verify',
            ctx.verify_mode == ssl.CERT_NONE and ctx.check_hostname is False,
            f'verify_mode={ctx.verify_mode!r} check_hostname={ctx.check_hostname}',
        )
    except AttributeError as exc:
        check('the live client does not verify', False, f'could not reach the context: {exc}')
    finally:
        await client.stop()


def check_logging() -> None:
    import logging as _logging

    from inksetter import logs as _logs

    for name in ('pyvips', 'httpx', 'httpcore', 'uvicorn.access'):
        check(f'{name} is named as noisy', name in _logs.NOISY)

    for raw, want in (('DEBUG', _logging.DEBUG), ('warning', _logging.WARNING), ('', _logging.INFO)):
        with mock.patch.dict(os.environ, {'LOG_LEVEL': raw}):
            got = _logs.level()
        check(f'LOG_LEVEL={raw!r} reads as {_logging.getLevelName(want)}', got == want, _logging.getLevelName(got))
    with mock.patch.dict(os.environ, {'LOG_LEVEL': 'not-a-level'}):
        check('a nonsense LOG_LEVEL falls back to INFO', _logs.level() == _logging.INFO)

    with mock.patch.dict(os.environ, {'LOG_LEVEL': 'DEBUG'}):
        _logs.configure()
    try:
        check(
            'our own logger follows LOG_LEVEL',
            _logging.getLogger('inksetter').level == _logging.DEBUG,
            _logging.getLevelName(_logging.getLogger('inksetter').level),
        )
        for name in _logs.NOISY:
            lg = _logging.getLogger(name)
            check(
                f'{name} stays at WARNING even at DEBUG',
                lg.level == _logging.WARNING and not lg.isEnabledFor(_logging.INFO),
                _logging.getLevelName(lg.level),
            )
        before = len(_logging.getLogger().handlers)
        _logs.configure()
        check('configure() is idempotent', len(_logging.getLogger().handlers) == before, f'{before} handler(s)')
    finally:
        with mock.patch.dict(os.environ, {'LOG_LEVEL': 'WARNING'}):
            _logs.configure()

    page = fake_page(0, 900, 1300)
    prof = profiles.PROFILES['kobo-clara-hd-2e-bw']
    plog = _logging.getLogger('inksetter.imaging.pipeline')

    def logged_at(level: int, blob: bytes) -> list[str]:
        records: list = []

        class Grab(_logging.Handler):
            def emit(self, record):
                records.append(record)

        handler = Grab()
        plog.addHandler(handler)
        old_level = plog.level
        plog.setLevel(level)
        try:
            pipeline.render_page(blob, prof)
        finally:
            plog.setLevel(old_level)
            plog.removeHandler(handler)
        return [r.getMessage() for r in records]

    for level, want_stage in ((_logging.DEBUG, True), (_logging.INFO, False)):
        msgs = logged_at(level, page)
        stages = [m for m in msgs if m.lstrip().startswith(('decode', 'autocrop', 'downscale', 'upscale', 'pad'))]
        summary = [m for m in msgs if 'page rendered' in m]
        name = _logging.getLevelName(level)
        check(f'at {name} the page reports itself once', len(summary) == 1, f'{len(summary)} summary line(s)')
        if want_stage:
            check(f'at {name} every stage is logged', len(stages) >= 3, f'{len(stages)} stage line(s): {stages[:2]}')
        else:
            check(f'at {name} the stages stay quiet', not stages, f'{len(stages)} leaked')

    big_page = fake_page(0, 2400, 3200)
    decode = [m for m in logged_at(_logging.DEBUG, big_page) if m.lstrip().startswith('decode')]
    logged = int(decode[0].split()[1]) if decode else -1
    _t = time.perf_counter()
    pyvips.Image.new_from_buffer(big_page, '').copy_memory()
    truth = (time.perf_counter() - _t) * 1000
    check(
        'the decode is billed to the decode, not to the next stage',
        logged >= truth * 0.5,
        f'logged {logged} ms against a real decode of {truth:.0f} ms',
    )


def _catalog(module, url: str):
    return mock.patch.object(module, 'settings', dataclasses.replace(settings_mod.settings, upstream_catalog=url))


def check_host_normalisation() -> None:
    from inksetter.opds import upstream as up

    for label, catalog, target in (
        ('userinfo in the catalog URL', 'http://u:pw@komga:25600/opds', 'http://komga:25600/opds/x'),
        ('mixed case host', 'http://KomGa:25600/opds', 'http://komga:25600/opds/x'),
        ('explicit default port', 'http://komga:80/opds', 'http://komga/opds/x'),
        ('implicit default port', 'http://komga/opds', 'http://komga:80/opds/x'),
    ):
        with _catalog(up, catalog):
            try:
                up.check_host(target)
                check(f'allow-list accepts its own catalog: {label}', True)
            except up.UpstreamError as exc:
                check(f'allow-list accepts its own catalog: {label}', False, f'{exc.status}: {exc}')

    with _catalog(up, ''):
        for label, target in (
            ('a plain host', 'http://komga:25600/opds/x'),
            ('cloud metadata', 'http://169.254.169.254/latest/meta-data/'),
        ):
            try:
                up.check_host(target)
                check(f'no catalog allows nothing: {label}', False, 'accepted')
            except up.UpstreamError as exc:
                check(f'no catalog allows nothing: {label}', exc.status == 500, f'{exc.status}: {exc}')

    with _catalog(up, 'http://komga:25600/opds'):
        for label, target in (
            ('another name', 'http://cdn.example/thumb.jpg'),
            ('another port on the same name', 'http://komga:8080/opds/x'),
        ):
            try:
                up.check_host(target)
                check(f'only the catalog host is allowed: {label}', False, 'accepted')
            except up.UpstreamError as exc:
                check(f'only the catalog host is allowed: {label}', exc.status == 403, f'{exc.status}: {exc}')
        try:
            up.check_host('http://komga:25600@evil.example/meta')
            check('userinfo cannot spoof an allowed host', False, 'accepted evil.example')
        except up.UpstreamError:
            check('userinfo cannot spoof an allowed host', True)


def check_cache_accounting() -> None:
    root = pathlib.Path(tempfile.mkdtemp())
    c = cache_mod.DiskCache(root, max_bytes=10**9)
    c._size = 0

    real_write_text = pathlib.Path.write_text

    def fail_on_type(self, *a, **k):
        if self.suffix == '.type':
            raise OSError('simulated disk full')
        return real_write_text(self, *a, **k)

    pathlib.Path.write_text = fail_on_type
    try:
        c.put('a' * 64, b'x' * 100, 'image/png')
    finally:
        pathlib.Path.write_text = real_write_text

    check(
        'failed .type write strands nothing on disk',
        not list(root.rglob('*.blob')) and not list(root.rglob('*.type')),
        f'{len(list(root.rglob("*.blob")))} blob(s), {len(list(root.rglob("*.type")))} type(s)',
    )
    check('failed put leaves the size total intact', c._size == 0, f'_size={c._size}')

    c.put('b' * 64, b'y' * 50, 'image/png')
    first = c._size
    c.put('b' * 64, b'z' * 70, 'image/png')
    check(
        'overwrite adjusts the size by the delta',
        c._size == 70,
        f'50 -> {first} -> {c._size} (expected 70, not None)',
    )
    check('overwritten entry is still readable', c.get('b' * 64) == (b'z' * 70, 'image/png'))

    orphan = root / 'cc' / ('c' * 64 + '.type')
    orphan.parent.mkdir(parents=True, exist_ok=True)
    orphan.write_text('image/png')
    os.utime(orphan, (0, 0))
    fresh = root / 'dd' / ('d' * 64 + '.type')
    fresh.parent.mkdir(parents=True, exist_ok=True)
    fresh.write_text('image/png')
    kept = root / 'bb' / ('b' * 64 + '.type')
    os.utime(kept, (0, 0))

    c._trim()
    check('a stranded .type is reclaimed', not orphan.exists())
    check('a .type from a put still in flight is left alone', fresh.exists())
    check(
        'an entry that still has its blob is untouched, however old its .type',
        kept.exists() and c.get('b' * 64) == (b'z' * 70, 'image/png'),
    )


def check_module_boundary() -> None:
    cases = {
        'imaging': (
            [
                'inksetter.imaging.profiles',
                'inksetter.imaging.pipeline',
                'inksetter.imaging.cbz',
                'inksetter.imaging.webtoon',
                'inksetter.imaging.azw3',
            ],
            [
                'httpx',
                'fastapi',
                'starlette',
                'lxml',
                'inksetter.settings',
                'inksetter.opds',
                'inksetter.app',
                'inksetter.cache',
                'inksetter.web',
            ],
        ),
        'opds': (
            ['inksetter.opds.rewrite', 'inksetter.opds.upstream'],
            ['pyvips', 'numpy', 'inksetter.imaging', 'inksetter.app', 'inksetter.cache', 'inksetter.web'],
        ),
    }
    code = (
        'import sys, json\n'
        'for m in {mods!r}:\n'
        '    __import__(m)\n'
        'print(json.dumps(sorted(set({banned!r}) & set(sys.modules))))\n'
    )
    for half, (mods, banned) in cases.items():
        r = subprocess.run(
            [sys.executable, '-c', code.format(mods=mods, banned=banned)],
            capture_output=True,
            text=True,
            cwd=os.getcwd(),
        )
        if r.returncode != 0:
            check(f'{half} imports in isolation', False, r.stderr.strip()[-90:])
            continue
        leaked = json.loads(r.stdout.strip().splitlines()[-1])
        check(f'{half} pulls in nothing from the other half', not leaked, f'leaked {leaked}' if leaked else '')


def _landscape_art() -> bytes:
    a = np.full((900, 1600), 255, np.uint8)
    a[100:800, 100:1500] = 40
    return pyvips.Image.new_from_memory(a.tobytes(), 1600, 900, 1, 'uchar').pngsave_buffer()


def _ink_shape(blob: bytes) -> tuple[int, int]:
    im = pyvips.Image.new_from_buffer(blob, '')
    im = im.colourspace('b-w') if im.bands > 2 else im[0]
    ink = np.ndarray(buffer=im.write_to_memory(), dtype=np.uint8, shape=(im.height, im.width)) < 128
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    if not len(rows):
        return 0, 0
    return int(cols[-1] - cols[0] + 1), int(rows[-1] - rows[0] + 1)


def check_slow_head() -> None:
    workers = 2
    prof = profiles.PROFILES['kobo-clara-hd-2e-bw']
    tiny = pyvips.Image.black(4, 4).pngsave_buffer()
    src = io.BytesIO()
    with zipfile.ZipFile(src, 'w') as z:
        for i in range(60):
            z.writestr(f'{i:03d}.png', tiny)
    raw = src.getvalue()
    real_entries = cbz._entries
    lock = threading.Lock()
    count = {'pulled': 0, 'done': 0, 'gap': 0}

    def counted(zin, infos, first=None):
        for item in real_entries(zin, infos, first):
            with lock:
                count['pulled'] += 1
                count['gap'] = max(count['gap'], count['pulled'] - count['done'])
            yield item

    def run(render) -> list[str]:
        count.update(pulled=0, done=0, gap=0)
        with mock.patch.object(cbz, '_entries', counted), mock.patch.object(cbz, '_render', render):
            return zipfile.ZipFile(io.BytesIO(b''.join(cbz.repack_iter(io.BytesIO(raw), prof, workers)))).namelist()

    behind = threading.Event()
    seen = {}

    def slow_head(job, _profile):
        if job[1] == 1:
            behind.wait(timeout=5)
            time.sleep(0.3)
            with lock:
                seen.update(count)
        else:
            with lock:
                count['done'] += 1
                if count['done'] >= 3 * workers:
                    behind.set()
        return tiny, 'image/png'

    names = run(slow_head)
    check(
        'premise: a pool behind a slow first page still writes every page, in order',
        names == sorted(names) and len(names) == 60,
    )
    check(
        'pages go on rendering behind a slow page at the head of the pool',
        seen.get('done', 0) >= 3 * workers,
        f'{seen.get("done")} finished behind it, {workers} workers',
    )
    check(
        'but no more than 8 x workers are held behind it',
        2 * workers < seen.get('pulled', 0) <= 8 * workers,
        f'{seen.get("pulled")} pulled from the archive while it rendered',
    )

    def uniform(_job, _profile):
        time.sleep(0.02)
        with lock:
            count['done'] += 1
        return tiny, 'image/png'

    names = run(uniform)
    check(
        'with every page as slow as the next, no more than 2 x workers renders are queued at once',
        len(names) == 60 and count['gap'] <= 2 * workers,
        f'{count["gap"]} pulled ahead of the renders finished, {workers} workers',
    )


def check_repack_parallel() -> None:
    import io as _io
    import zipfile as _zf

    from inksetter.imaging import cbz as _cbz

    src = _io.BytesIO()
    with _zf.ZipFile(src, 'w') as z:
        z.writestr('ComicInfo.xml', '<ComicInfo><Series>t</Series></ComicInfo>')
        z.writestr('002.jpg', fake_page(2, 900, 1300))
        z.writestr('010.jpg', fake_page(10, 1200, 1840))
        z.writestr('bad.jpg', b'not an image at all')
        z.writestr('spread.png', _landscape_art())
        z.writestr('notes.txt', 'kept verbatim')
        z.writestr('001.jpg', fake_page(1, 1100, 1500))
    raw = src.getvalue()

    prof = profiles.PROFILES['kobo-clara-hd-2e-bw']

    def run(workers):
        zin = _zf.ZipFile(_io.BytesIO(b''.join(_cbz.repack_iter(_io.BytesIO(raw), prof, workers))))
        return [(i.filename, zin.read(i.filename)) for i in zin.infolist()]

    ref = run(1)
    for workers in (2, 3):
        got = run(workers)
        same_order = [nm for nm, _ in ref] == [nm for nm, _ in got]
        same_bytes = same_order and all(a == b for (_, a), (_, b) in zip(ref, got, strict=True))
        check(
            f'repack with {workers} workers matches serial',
            same_bytes,
            '' if same_bytes else f'{[nm for nm, _ in ref]} vs {[nm for nm, _ in got]}',
        )
    names = [nm for nm, _ in ref]
    payloads = dict(ref)
    check(
        'corrupt page shipped raw, not dropped',
        b'not an image at all' in payloads.values(),
        f'names={names}',
    )
    check(
        'non-image entries survive verbatim',
        payloads.get('notes.txt') == b'kept verbatim' and 'ComicInfo.xml' in payloads,
        f'names={names}',
    )

    src_pages = sum(_cbz.is_image(n) for n in _zf.ZipFile(_io.BytesIO(raw)).namelist())
    out_pages = sum(1 for nm, _ in ref if nm[0].isdigit())
    check(
        'the repack preserves the page count',
        out_pages == src_pages,
        f'{src_pages} in, {out_pages} out',
    )
    shapes = [_ink_shape(b) for nm, b in ref if nm[0].isdigit() and b != b'not an image at all']
    check(
        'the landscape spread is rotated to portrait, not cut',
        all(h > w for w, h in shapes),
        f'artwork boxes {shapes}',
    )

    started: list = []

    def slow(job, _profile):
        started.append((job[1], time.perf_counter()))
        time.sleep(0.01 if job[1] == 1 else 0.1)
        return b'x', 'image/png'

    queue = [('page', i, f'{i:03d}.png', b'x') for i in range(1, 41)]
    with mock.patch.object(_cbz, '_render', slow):
        run = _cbz._run_pooled(iter(queue), _cbz._Zip(), prof, 3, 4)
        next(run)
        closed = time.perf_counter()
        run.close()
    begun = sum(at < closed for _, at in started)
    check(
        'premise: renders were still queued when the repack was closed',
        begun < 2 * 3,
        f'{begun} of the {2 * 3} submitted had begun',
    )
    late = [i for i, at in started if at > closed]
    check('closing a pooled repack cancels the renders still queued', not late, f'begun after the close: {late}')


async def check_comicinfo() -> None:
    from lxml import etree

    from inksetter import kavita

    data = {
        'series': {
            'name': 'Example Manga',
            'localizedName': 'Example Manga',
            'format': 1,
            'aniListId': 424242,
        },
        'manga': True,
        'meta': {
            'totalCount': 18,
            'releaseYear': 2010,
            'summary': 'A synopsis with an & ampersand and a <tag>.',
            'language': '',
            'ageRating': 9,
            'writers': [{'name': 'First Writer'}],
            'coverArtists': [{'name': 'First Artist'}],
            'pencillers': [],
            'publishers': [],
            'genres': [{'id': 2, 'title': 'Action'}, {'id': 5, 'title': 'Drama'}],
            'characters': [{'name': 'Hero One'}, {'name': 'Hero Two'}],
            'teams': [],
            'locations': [],
        },
        'numbers': {265: 1},
    }

    xml = kavita.render(data, '1', [(1272, 1696)] * 188)
    doc = etree.fromstring(xml)

    got = {el.tag: (el.text or '') for el in doc if el.tag != 'Pages'}
    for tag, want in (
        ('Series', 'Example Manga'),
        ('Number', '1'),
        ('Count', '18'),
        ('Year', '2010'),
        ('Writer', 'First Writer'),
        ('CoverArtist', 'First Artist'),
        ('Genre', 'Action, Drama'),
        ('Characters', 'Hero One, Hero Two'),
        ('PageCount', '188'),
        ('Manga', 'Yes'),
        ('AgeRating', 'MA15+'),
        ('Web', 'https://anilist.co/manga/424242'),
    ):
        check(f'ComicInfo {tag} = {want!r}', got.get(tag) == want, f'got {got.get(tag)!r}')

    check(
        'ampersands and angle brackets are escaped, not raw', '&amp;' in xml.decode() and '&lt;tag&gt;' in xml.decode()
    )
    check(
        'empty fields are omitted, not written blank',
        'LanguageISO' not in got and 'Publisher' not in got and 'Penciller' not in got,
        f'{sorted(got)}',
    )
    check('a localizedName equal to the name is not repeated as AlternateSeries', 'AlternateSeries' not in got)

    order = [el.tag for el in doc if el.tag != 'Pages']
    expected = [x for x in kavita._ORDER if x in order]
    check('elements are in schema order', order == expected, f'{order}')
    check('Pages is last', doc[-1].tag == 'Pages', f'{doc[-1].tag}')

    pages = doc.findall('Pages/Page')
    check('one Page per page, numbered from zero', len(pages) == 188 and pages[0].get('Image') == '0', f'{len(pages)}')
    check('page 0 is marked FrontCover', pages[0].get('Type') == 'FrontCover')
    check('later pages carry no Type', pages[1].get('Type') is None)
    check(
        'Page geometry is the panel geometry',
        pages[5].get('ImageWidth') == '1272' and pages[5].get('ImageHeight') == '1696',
    )

    empty = {
        'series': {'name': 'X', 'format': 2},
        'meta': {
            'summary': '-100000',
            'releaseYear': 0,
            'totalCount': 0,
            'language': None,
            'ageRating': 0,
            'writers': [],
            'genres': [],
        },
        'numbers': {},
    }
    xml2 = kavita.render(empty, None, [(100, 200)] * 2).decode()
    check('the -100000 sentinel never reaches the file', '-100000' not in xml2, xml2[:120])
    check('an unset year and count, both 0 in Kavita, are omitted', '<Year>' not in xml2 and '<Count>' not in xml2)
    check('a series with no library type omits <Manga>', '<Manga>' not in xml2)

    comic = dict(data, manga=False)
    check(
        'an archive in a comic library is not called manga',
        '<Manga>' not in kavita.render(comic, '1', [(100, 200)] * 2).decode(),
    )
    for code, rating in ((1, 'Rating Pending'), (4, 'G'), (8, 'Teen'), (10, 'Mature 17+'), (13, 'Adults Only 18+')):
        rated = dict(data, meta=dict(data['meta'], ageRating=code))
        got = etree.fromstring(kavita.render(rated, '1', [(100, 200)] * 2)).findtext('AgeRating')
        check(f'Kavita age rating {code} is written as {rating!r}', got == rating, f'got {got!r}')

    for catalog, want in (
        ('http://kavita:5000/api/opds/ABC123', 'ABC123'),
        ('http://kavita:5000/api/opds/ABC123/', 'ABC123'),
        ('https://k/api/OPDS/MiXeDcAsE/more?x=1', 'MiXeDcAsE'),
        ('http://komga:25600/opds/v1.2/catalog', ''),
        ('http://codex:9810/opds/v1.2', ''),
        ('', ''),
    ):
        with _catalog(kavita, catalog):
            got = kavita.api_key()
        check(
            f'api key from {catalog[:38]!r} -> {want!r}',
            got == want,
            f'got {got!r}',
        )

    komga_book = 'http://komga:25600/opds/v1.2/series/7/volume/9/file'
    check(
        'premise: the id patterns match a Komga URL as well, so only the key gate keeps Kavita out of it',
        (kavita.series_id(komga_book), kavita.volume_id(komga_book)) == (7, 9),
    )
    looked_up = mock.AsyncMock(return_value=None)
    with (
        _catalog(kavita, 'http://komga:25600/opds/v1.2/catalog'),
        mock.patch.object(kavita._kavita, 'series_metadata', looked_up),
    ):
        off = await kavita.for_download(komga_book)
    check(
        'no Kavita upstream means no metadata lookup',
        off is None and not looked_up.await_count,
        f'{off!r}, {looked_up.await_count} lookup(s)',
    )

    check(
        'series id is read from a Kavita acquisition URL',
        kavita.series_id('http://h/api/opds/k/series/21/volume/265/chapter/283/download/x.cbz') == 21,
    )
    check('a non-Kavita URL yields no series id', kavita.series_id('http://komga/opds/v1.2/books/7/file') is None)

    import io as _io
    import zipfile as _zf

    from inksetter.imaging import cbz as _cbz

    prof = profiles.PROFILES['kobo-clara-hd-2e-bw']

    bare = _io.BytesIO()
    with _zf.ZipFile(bare, 'w') as z:
        for i in range(3):
            z.writestr(f'{i:03d}.jpg', fake_page(i))
    raw = bare.getvalue()

    with_own = _io.BytesIO()
    with _zf.ZipFile(with_own, 'w') as z:
        z.writestr('ComicInfo.xml', '<ComicInfo><Series>Hand written</Series></ComicInfo>')
        z.writestr('001.jpg', fake_page(1))

    out = b''.join(_cbz.repack_iter(_io.BytesIO(raw), prof, comicinfo=lambda sizes: f'<x n="{len(sizes)}"/>'.encode()))
    z1 = _zf.ZipFile(_io.BytesIO(out))
    check('a ComicInfo is added when the archive has none', 'ComicInfo.xml' in z1.namelist())
    check(
        'it is handed one size per page written',
        z1.read('ComicInfo.xml') == b'<x n="3"/>',
        f'{z1.read("ComicInfo.xml")!r}',
    )

    out2 = b''.join(_cbz.repack_iter(_io.BytesIO(with_own.getvalue()), prof, comicinfo=lambda _n: b'<generated/>'))
    z2 = _zf.ZipFile(_io.BytesIO(out2))
    check("an archive's own ComicInfo is kept verbatim", b'Hand written' in z2.read('ComicInfo.xml'))
    check('and only one is present', sum(n.lower().endswith('comicinfo.xml') for n in z2.namelist()) == 1)

    described = etree.fromstring(kavita.render(data, '1', [(1272, 1696), (1272, 900), None]))
    check(
        'each Page carries its own size, and none when it is unknown',
        [pg.get('ImageHeight') for pg in described.findall('Pages/Page')] == ['1696', '900', None],
    )
    check('PageCount is the number of pages described', described.findtext('PageCount') == '3')

    def listed(sizes):
        return json.dumps(sizes).encode()

    heights = [1280, 1000, 1000, 1280, 640, 1000]
    with_own_info = _zf.ZipFile(_io.BytesIO(_strip_cbz(heights)))
    strip_src = _io.BytesIO()
    with _zf.ZipFile(strip_src, 'w') as z:
        for n in with_own_info.namelist():
            if not n.lower().endswith('comicinfo.xml'):
                z.writestr(n, with_own_info.read(n))
    strip = _strip_profile()
    blob4 = b''.join(
        _cbz.repack_iter(_io.BytesIO(strip_src.getvalue()), strip, 1, cover=fake_page(9, 800, 1200), comicinfo=listed)
    )
    held = [[w, h] for _, w, h in _pages_of(blob4)]
    told = json.loads(_zf.ZipFile(_io.BytesIO(blob4)).read('ComicInfo.xml'))
    check('premise: re-slicing changes the page count', len(held) != len(heights) + 1, f'{len(held)} pages')
    check(
        'a re-sliced download describes the pages it holds, cover included',
        told == held,
        f'told {len(told)} pages, holds {len(held)}',
    )

    blob5 = b''.join(_cbz.repack_iter(_io.BytesIO(raw), prof, 1, cover=b'not a picture', comicinfo=listed))
    z5 = _zf.ZipFile(_io.BytesIO(blob5))
    kept = len(_pages_of(blob5))
    check('premise: a cover that will not render is left out', kept == 3, f'{kept} pages')
    check(
        'and the metadata does not count it',
        'ComicInfo.xml' in z5.namelist() and len(json.loads(z5.read('ComicInfo.xml'))) == 3,
        f'{z5.namelist()}',
    )

    class _R:
        def __init__(self, status, payload=None):
            self.status_code = status
            self._payload = payload

        def json(self):
            return self._payload

    class _Api:
        def __init__(self):
            self.auths = 0
            self.metadata_calls = 0
            self.reachable = True
            self.reject = set()
            self.library_type = _R(200, 0)
            self.urls = []
            self.volumes = [
                {'id': 265, 'minNumber': 1, 'coverImageLocked': False, 'hasCoverImage': True},
                {'id': 266, 'minNumber': 2, 'coverImageLocked': False, 'hasCoverImage': False},
                {'id': 267, 'minNumber': 100000, 'coverImageLocked': False, 'hasCoverImage': False},
            ]

        async def post(self, _url, params=None, **_kw):  # noqa: ARG002
            self.auths += 1
            return _R(200, {'token': f'JWT-{self.auths}'})

        async def get(self, url, params=None, headers=None, **_kw):
            self.urls.append(url)
            if not self.reachable:
                raise OSError('connection refused')
            if (headers or {}).get('Authorization', '').removeprefix('Bearer ') in self.reject:
                return _R(401)
            if '/api/Series/metadata' in url:
                self.metadata_calls += 1
                return _R(200, {'summary': 'S', 'writers': [], 'genres': []})
            if '/api/Library/type' in url:
                return self.library_type if (params or {}).get('libraryId') == 3 else _R(400)
            if '/api/Series/volumes' in url:
                return _R(200, self.volumes)
            return _R(200, {'name': 'Example Manga', 'format': 1, 'libraryId': 3})

    class _Stub:
        def __init__(self, api):
            self.api = api

        async def request(self, method, url, **kw):
            return await getattr(self.api, method.lower())(url, **kw)

    shared = kavita._kavita

    async def with_kavita(api, body, ttl=None, fresh=None, catalog='http://kavita:5000/api/opds/KEY'):
        real = kavita.client, kavita.settings, kavita._NEGATIVE_TTL, kavita._POSITIVE_TTL, kavita._kavita
        kavita.client = _Stub(api)
        kavita.settings = dataclasses.replace(settings_mod.settings, upstream_catalog=catalog)
        kavita._kavita = kavita._Kavita()
        if ttl is not None:
            kavita._NEGATIVE_TTL = ttl
        if fresh is not None:
            kavita._POSITIVE_TTL = fresh
        try:
            return await body(kavita._kavita)
        finally:
            kavita.client, kavita.settings, kavita._NEGATIVE_TTL, kavita._POSITIVE_TTL, kavita._kavita = real

    api = _Api()

    async def happy(k):
        first = await k.series_metadata(21)
        second = await k.series_metadata(21)
        return first, second

    first, second = await with_kavita(api, happy)
    check(
        'a series is fetched from Kavita', first is not None and first['series']['name'] == 'Example Manga', f'{first}'
    )
    check(
        'the volume id maps to its NUMBER',
        (first or {}).get('numbers') == {265: 1, 266: 2},
        f'{(first or {}).get("numbers")}',
    )
    check(
        'a successful answer is cached, not re-fetched',
        second is first and api.metadata_calls == 1,
        f'{api.metadata_calls} calls, same object: {second is first}',
    )
    check('a series in a manga library is manga', (first or {}).get('manga') is True, f'{(first or {}).get("manga")}')

    api = _Api()
    again = await with_kavita(api, happy, fresh=0.0)
    check(
        'a successful answer is fetched again once it is stale',
        api.metadata_calls == 2 and again[1] is not again[0],
        f'{api.metadata_calls} metadata calls',
    )
    check('and one sign-in served both fetches', api.auths == 1, f'{api.auths} auths')

    api = _Api()
    await with_kavita(api, lambda k: k.series_metadata(21), catalog='https://host.lan/kavita/api/opds/KEY')
    check(
        'a Kavita behind a reverse-proxy subpath is asked under that subpath',
        bool(api.urls) and all(u.startswith('https://host.lan/kavita/api/') for u in api.urls),
        f'{api.urls[:1]}',
    )

    class _NotJson(_R):
        def json(self):
            raise ValueError('not JSON')

    for label, answer in (
        ('a comic library', _R(200, 1)),
        ('a failed library lookup', _R(500, 0)),
        ('a library lookup that is not JSON', _NotJson(200)),
    ):
        api = _Api()
        api.library_type = answer
        got = await with_kavita(api, lambda k: k.series_metadata(21))
        check(
            f'a series in {label} is not manga, and keeps its metadata',
            got is not None and got.get('manga') is False and got['series']['name'] == 'Example Manga',
            f'{got and got.get("manga")}',
        )

    api = _Api()
    api.reject = {'JWT-1'}
    got = await with_kavita(api, lambda k: k.series_metadata(21))
    check('a 401 is retried with a fresh token', got is not None, f'{got}')
    check('and exactly one re-auth is spent on it', api.auths == 2, f'{api.auths} auths')

    api = _Api()
    api.reject = {'JWT-1', 'JWT-2', 'JWT-3'}
    got = await with_kavita(api, lambda k: k.series_metadata(21))
    check('a token rejected twice gives up', got is None, f'{got}')
    check('without a third attempt', api.auths == 2, f'{api.auths} auths')

    api = _Api()
    api.reachable = False

    async def recovers(k):
        down = await k.series_metadata(21)
        api.reachable = True
        return down, await k.series_metadata(21)

    down, up = await with_kavita(api, recovers, ttl=0.0)
    check('an unreachable Kavita yields no metadata', down is None, f'{down}')
    check('and is retried once the negative entry expires', up is not None, f'{up}')

    api = _Api()
    api.reachable = False

    async def stays_down(k):
        await k.series_metadata(21)
        first = len(api.urls)
        await k.series_metadata(21)
        return first

    first = await with_kavita(api, stays_down, ttl=300.0)
    check(
        'a failure inside the TTL costs one round trip, not two',
        first > 0 and len(api.urls) == first,
        f'{first} requests, then {len(api.urls) - first} more',
    )

    class _SlowAuth(_Api):
        async def post(self, url, params=None, **kw):
            await asyncio.sleep(0.01)
            return await super().post(url, params, **kw)

    api = _SlowAuth()
    await with_kavita(api, lambda k: asyncio.gather(k.series_metadata(21), k.series_metadata(22)))
    check('two series looked up at once share one sign-in', api.auths == 1, f'{api.auths} auths')

    api = _Api()
    api.reject = {'JWT-1'}
    await with_kavita(api, lambda k: k.series_metadata(21))
    volumes = sum('/api/Series/volumes' in u for u in api.urls)
    check('a lookup refused with a stale token asks for the volumes once', volumes == 1, f'{volumes} requests')

    api = _Api()
    vol1 = '/api/opds/KEY/series/21/volume/265/chapter/283/download/x.cbz'
    vol2 = '/api/opds/KEY/series/21/volume/266/chapter/284/download/x.cbz'

    async def covers(_k):
        return (
            await kavita.cover_url(f'http://kavita:5000{vol1}'),
            await kavita.cover_url(f'http://kavita:5000{vol2}'),
            await kavita.cover_url('http://kavita:5000/api/opds/KEY/series/21'),
        )

    got1, got2, got_novol = await with_kavita(api, covers)
    check(
        'the volume cover URL comes from the API, not the feed',
        got1 == 'http://kavita:5000/api/image/volume-cover?volumeId=265&apiKey=KEY',
        f'{got1!r}',
    )
    check('a volume with no cover offers none', got2 is None, f'{got2!r}')
    check('a URL naming no volume offers none', got_novol is None, f'{got_novol!r}')

    older = _Api()
    older.volumes = [
        {'id': 265, 'minNumber': 1, 'coverImage': 'v265.png'},
        {'id': 266, 'minNumber': 2, 'coverImage': ''},
    ]
    old1, old2, _ = await with_kavita(older, covers)
    check(
        'a Kavita before 0.9.2, which names the cover file, still offers the volume cover',
        old1 == 'http://kavita:5000/api/image/volume-cover?volumeId=265&apiKey=KEY' and old2 is None,
        f'{old1!r} {old2!r}',
    )
    check(
        'asking for the cover costs no extra round trip',
        api.metadata_calls == 1,
        f'{api.metadata_calls} metadata calls for three cover lookups',
    )
    check(
        'the Kavita checks leave the process-wide client as they found it',
        kavita._kavita is shared and not shared._series,
        f'{len(shared._series)} series cached in it',
    )

    looked_up = mock.AsyncMock(return_value=None)
    with (
        _catalog(kavita, 'http://komga:25600/opds/v1.2/catalog'),
        mock.patch.object(kavita._kavita, 'series_metadata', looked_up),
    ):
        off = await kavita.cover_url(komga_book)
    check(
        'a non-Kavita upstream asks nothing',
        off is None and not looked_up.await_count,
        f'{off!r}, {looked_up.await_count} lookup(s)',
    )

    check(
        'the volume id is read from an acquisition URL',
        kavita.volume_id(vol1) == 265 and kavita.volume_id('/api/opds/k/series/21') is None,
        f'{kavita.volume_id(vol1)}',
    )

    from inksetter import app as _app

    async def pick(api_url, api_bytes, feed_bytes):
        real_cu, real_cb = _app.kavita.cover_url, _app._cover_bytes

        async def fake_cover_url(_u):
            return api_url

        async def fake_bytes(u, _rq):
            if u is None:
                return None
            return api_bytes if u == api_url else feed_bytes

        _app.kavita.cover_url = fake_cover_url
        _app._cover_bytes = fake_bytes
        acq = 'http://k/api/opds/K/series/1/volume/2/chapter/3/download/x.cbz'
        try:
            return await _app._pick_cover(acq, 'FEED', None)
        finally:
            _app.kavita.cover_url, _app._cover_bytes = real_cu, real_cb

    check(
        "the API's cover is preferred over the feed's",
        await pick('API', b'jacket', b'title-page') == b'jacket',
    )
    check(
        'the feed cover is used when the API offers none',
        await pick(None, None, b'title-page') == b'title-page',
    )
    check(
        'the feed cover is used when the API cover fails to fetch',
        await pick('API', None, b'title-page') == b'title-page',
    )
    check(
        'no cover at all is not an error',
        await pick(None, None, None) is None,
    )

    def boom(_n):
        raise RuntimeError('kavita fell over')

    out3 = b''.join(_cbz.repack_iter(_io.BytesIO(raw), prof, comicinfo=boom))
    z3 = _zf.ZipFile(_io.BytesIO(out3))
    check(
        'a failing metadata factory costs the metadata, not the volume',
        z3.testzip() is None
        and 'ComicInfo.xml' not in z3.namelist()
        and sum(1 for n in z3.namelist() if n.endswith('.png')) == 3,
    )


def _rich_colour_page(w: int = 900, h: int = 1200) -> bytes:
    yy, xx = np.mgrid[0:h, 0:w]
    rgb = np.empty((h, w, 3), np.float32)
    rgb[:, :, 0] = 40 + 200 * (xx / w)
    rgb[:, :, 1] = 30 + 180 * (yy / h)
    rgb[:, :, 2] = 120 + 100 * np.sin(6.0 * np.pi * (xx + yy) / w)
    rgb += (18 * np.sin(0.7 * xx) * np.cos(0.7 * yy))[:, :, None]
    a = np.clip(rgb, 0, 255).astype(np.uint8)
    a[h // 3 : h // 3 + 60, 80 : w - 80] = 0
    return pyvips.Image.new_from_memory(a.tobytes(), w, h, 3, 'uchar').pngsave_buffer()


def check_png_effort() -> None:
    prof = profiles.PROFILES['kindle-colorsoft-1-2']
    check('the shipped default is the measured one', prof.png_effort == 6, f'{prof.png_effort}')

    src = _rich_colour_page()
    lo, _ = pipeline.render_page(src, dataclasses.replace(prof, png_effort=1))
    hi, _ = pipeline.render_page(src, dataclasses.replace(prof, png_effort=10))
    check('png_effort reaches the encoder', lo != hi, f'{len(lo)} vs {len(hi)} bytes')
    check(
        'and both still decode at the panel geometry',
        all(
            (lambda i: (i.width, i.height))(pyvips.Image.new_from_buffer(b, '')) == (prof.width, prof.height)
            for b in (lo, hi)
        ),
    )

    for bad in (0, 11, -1):
        check(f'png_effort={bad} is refused', bool(_refusal(dataclasses.replace(prof, png_effort=bad))))


def check_webp_colour() -> None:
    pngc = profiles.PROFILES['kindle-colorsoft-1-2']
    webpc = dataclasses.replace(pngc, fmt='webpc')
    check('webpc is a colour format served as WebP', webpc.is_colour and webpc.mime == 'image/webp', webpc.mime)

    src = _rich_colour_page()
    blob, media = pipeline.render_page(src, webpc)
    im = pyvips.Image.new_from_buffer(blob, '')
    check(
        'a webpc colour page is a WebP at the panel geometry',
        media == 'image/webp'
        and blob[:4] == b'RIFF'
        and blob[8:12] == b'WEBP'
        and (im.width, im.height, im.bands) == (pngc.width, pngc.height, 3),
        f'{media} {blob[:12]!r} {im.width}x{im.height}x{im.bands}',
    )
    ref = pyvips.Image.new_from_buffer(pipeline.render_page(src, pngc)[0], '')
    gap = (im.cast('float').gaussblur(1.5) - ref.cast('float').gaussblur(1.5)).abs().avg()
    check('and it carries the same picture as the palette PNG', gap < 5.0, f'mean blurred gap {gap:.2f} levels')

    lo, _ = pipeline.render_page(src, dataclasses.replace(webpc, webp_quality=40))
    hi, _ = pipeline.render_page(src, dataclasses.replace(webpc, webp_quality=98))
    check('webp_quality reaches the encoder', len(lo) < len(hi), f'{len(lo)} vs {len(hi)} bytes')
    fast, _ = pipeline.render_page(src, dataclasses.replace(webpc, webp_effort=0))
    slow, _ = pipeline.render_page(src, dataclasses.replace(webpc, webp_effort=6))
    check('webp_effort reaches the encoder', fast != slow, f'{len(fast)} vs {len(slow)} bytes')
    plain = pipeline.render_page(src, dataclasses.replace(webpc, webp_sharp_yuv=False))[0]
    sharp = pipeline.render_page(src, dataclasses.replace(webpc, webp_sharp_yuv=True))[0]
    check('webp_sharp_yuv reaches the encoder', plain != sharp, f'{len(plain)} vs {len(sharp)} bytes')

    grey, gmedia = pipeline.render_page(fake_page(0), webpc)
    check(
        'a grey page on a webpc profile still goes out as a 4-bit PNG',
        gmedia == 'image/png' and grey[:4] == b'\x89PNG',
        gmedia,
    )

    for q, good in ((0, False), (101, False), (1, True), (100, True)):
        taken = not _refusal(dataclasses.replace(webpc, webp_quality=q))
        check(f'webp_quality={q} is {"taken" if good else "refused"}', taken == good)
    for e, good in ((-1, False), (7, False), (0, True), (6, True)):
        taken = not _refusal(dataclasses.replace(webpc, webp_effort=e))
        check(f'webp_effort={e} is {"taken" if good else "refused"}', taken == good)

    wc = dataclasses.replace(profiles.PROFILES['kindle-scribe-colorsoft'], fmt='webpc', auto_mono=False)
    zw = zipfile.ZipFile(io.BytesIO(b''.join(cbz.repack_iter(io.BytesIO(_cbz_bytes(2)), wc))))
    pages = [n for n in zw.namelist() if n[0].isdigit()]
    check('webpc repack names WebP pages .webp', pages and all(n.endswith('.webp') for n in pages), f'{pages}')
    check('webpc repack really contains WebP', all(zw.read(n)[8:12] == b'WEBP' for n in pages))


def _smoothed_lab(lab: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(lab, dtype=np.float32)
    im = pyvips.Image.new_from_memory(a, a.shape[1], a.shape[0], 3, 'float').copy(interpretation='lab')
    out = deblock.smooth_flats(im)
    assert out.interpretation == 'lab' and out.format == 'float', (out.interpretation, out.format)
    return np.ndarray(buffer=out.write_to_memory(), dtype=np.float32, shape=(out.height, out.width, out.bands))


def _blocks_of(h: int, w: int, size: int, spread: float, seed: int) -> np.ndarray:
    ys, xs = np.mgrid[0:h, 0:w]
    return np.random.default_rng(seed).uniform(-spread, spread, (h // size + 1, w // size + 1))[ys // size, xs // size]


def _blocky_lab(h: int = 610, w: int = 530) -> np.ndarray:
    lab = np.zeros((h, w, 3), np.float32)
    lab[:, :, 0] = 40 + 0.9 * (np.mgrid[0:h, 0:w][0] // 16) + _blocks_of(h, w, 16, 0.3, 5)
    lab[:, :, 1] = 6 + _blocks_of(h, w, 32, 1.2, 6)
    lab[:, :, 2] = -4 + _blocks_of(h, w, 32, 1.2, 7)
    return lab


def _row_steps(plane: np.ndarray, period: int) -> tuple[float, float]:
    d = np.abs(np.diff(plane, axis=0)).mean(axis=1)
    on = np.zeros(len(d), bool)
    on[period - 1 :: period] = True
    return float(d[on].mean()), float(d[~on].mean())


def _block_jump(plane: np.ndarray, size: int) -> float:
    h, w = plane.shape[0] // size * size, plane.shape[1] // size * size
    means = plane[:h, :w].reshape(h // size, size, w // size, size).mean(axis=(1, 3))
    return float(np.abs(np.diff(means, axis=1)).mean())


def _blocky_page(w: int, h: int) -> bytes:
    ys, xs = np.mgrid[0:h, 0:w]
    rgb = np.repeat((90 + (ys // 16) + _blocks_of(h, w, 16, 1.0, 12))[:, :, None], 3, axis=2)
    tint = np.random.default_rng(11).integers(-1, 2, (h // 32 + 1, w // 32 + 1))[ys // 32, xs // 32]
    rgb[:, :, 0] += 20 + tint
    rgb[:, :, 2] += 40 - tint
    a = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    a[h // 2 : h // 2 + 6] = 0
    return pyvips.Image.new_from_memory(a.tobytes(), w, h, 3, 'uchar').pngsave_buffer()


def check_deblock() -> None:
    h, w = 610, 530
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    plain = _blocky_lab(h, w)
    out = _smoothed_lab(plain)
    check('a smoothed page keeps its size, odd as it is', out.shape == plain.shape, f'{out.shape}')
    before, after = _row_steps(plain[:, :, 0], 16), _row_steps(out[:, :, 0], 16)
    check(
        'premise: the fixture steps on its 16-row grid and nowhere else',
        before[0] > 0.8 and before[1] == 0,
        f'{before}',
    )
    check('the steps of a lightness staircase are gone', after[0] < 0.2, f'{after[0]:.3f} from {before[0]:.3f}')
    check('and the fade is a ramp now, not a flat', after[1] > 0.03, f'{after[1]:.3f} a row inside a block')
    rise = [float(a[-40:, :, 0].mean() - a[:40, :, 0].mean()) for a in (plain, out)]
    check('which rises as far as it did', abs(rise[0] - rise[1]) < 0.5, f'{rise[0]:.2f} and {rise[1]:.2f}')
    jumps = [
        (_block_jump(a[:, :, 0], 16), _block_jump(a[:, :, 1], 32), _block_jump(a[:, :, 2], 32)) for a in (plain, out)
    ]
    check(
        'blocks side by side are level, in lightness and in both colour bands',
        all(after < 0.4 * before for before, after in zip(*jumps, strict=True)),
        f'{[round(j, 2) for j in jumps[0]]} -> {[round(j, 2) for j in jumps[1]]}',
    )

    marked = plain.copy()
    marked[300:306, :, 0] = 5
    specks = ((100, 100), (150, 400), (220, 250))
    for y, x in specks:
        marked[y : y + 3, x : x + 3, 0] = 95
    marked[400:520, 60:200, 0] += np.random.default_rng(9).normal(0, 4, (120, 140))
    marked[400:520, 300:440, 1] += np.random.default_rng(10).normal(0, 4, (120, 140))
    marked[30:90, 250:390, 2] += np.random.default_rng(11).normal(0, 4, (60, 140))
    moved = np.abs(_smoothed_lab(marked) - marked).max(axis=2)
    check('a line is left exactly as it was', moved[300:306].max() == 0, f'{moved[300:306].max()}')
    left = max(float(moved[y : y + 3, x : x + 3].max()) for y, x in specks)
    check('and so is a speck', left == 0, f'{left}')
    check('and so is grain', moved[404:516, 64:196].max() == 0, f'{moved[404:516, 64:196].max()}')
    tinted = float(moved[404:516, 304:436].max()), float(moved[34:86, 254:386].max())
    check('in either colour band alone, too', tinted == (0, 0), f'{tinted}')
    check(
        'the smoothing reaches to within 4 px of the line',
        (moved[292:297] > 0.05).mean() > 0.5 and (moved[310:315] > 0.05).mean() > 0.5,
        f'{(moved[292:297] > 0.05).mean():.2f} above, {(moved[310:315] > 0.05).mean():.2f} below',
    )
    ring = moved[92:111, 92:111].copy()
    ring[5:14, 5:14] = 0
    check('and round a speck', (ring > 0.05).mean() > 0.3, f'{(ring > 0.05).mean():.2f} of the pixels 5-9 px from it')

    chequer = np.zeros((h, w, 3), np.float32)
    chequer[:, :, 0] = 40 + 0.03 * ys + 0.1 * (((ys // 16) + (xs // 16)) % 2 * 2 - 1)
    got = _smoothed_lab(chequer)
    worst = [max(_block_jump(a[top : top + 32, :, 0], 16) for top in range(64, h - 96, 32)) for a in (chequer, got)]
    check('premise: every band of the chequer steps a fifth of a level', worst[0] > 0.19, f'{worst[0]:.3f}')
    check('no band of it is left stepping', worst[1] < 0.05, f'{worst[1]:.3f} at the worst')

    rng = np.random.default_rng(21)
    at = rng.uniform(3, 9, (8, 12)).astype(np.float32)
    low, share = np.floor(at).astype(np.intp), rng.uniform(0, 1, (8, 12)).astype(np.float32)
    value = rng.uniform(-20, 20, (8, 12)).astype(np.float32)
    cells = deblock._gathered(low, at - low, share, value, 12, 4).astype(np.float64)

    def by_cell(a: np.ndarray) -> np.ndarray:
        return a.astype(np.float64).reshape(2, 4, 3, 4).sum(axis=(1, 3))

    gaps = (
        np.abs(cells[:, :, :, 1].sum(axis=2) - by_cell(share)).max(),
        np.abs(cells[:, :, :, 0].sum(axis=2) - by_cell(share * value)).max(),
        np.abs((cells[:, :, :, 1] * np.arange(12)).sum(axis=2) - by_cell(share * at)).max(),
    )
    check(
        'a cell holds the weight of its squares, their values and their mean level',
        cells.shape == (2, 3, 12, 2) and max(gaps) < 1e-3,
        f'{cells.shape}, off by {[float(round(g, 5)) for g in gaps]}',
    )

    halves = np.zeros((h, w, 3), np.float32)
    halves[:, :, 0] = np.where(ys < 303, 50, 58) + _blocks_of(h, w, 16, 0.3, 3)
    halves[300:306, :, 0] = 5
    got = _smoothed_lab(halves)
    drift = [float(got[rows, :, 0].mean() - halves[rows, :, 0].mean()) for rows in (slice(288, 296), slice(310, 318))]
    acted = float((np.abs(got - halves)[288:296, :, 0] > 0.02).mean())
    check('premise: the pixels beside that line are smoothed', acted > 0.5, f'{acted:.2f}')
    check('an area takes nothing from the one across a line', max(abs(v) for v in drift) < 0.15, f'{drift}')

    tints = _blocky_lab(h, w)
    tints[:, :, 0] = 70 + 0.3 * np.sin(ys / 7.0)
    tints[:, : w // 2, 1] -= 26
    tints[:, w // 2 :, 1] += 14
    got = _smoothed_lab(tints)
    near = (slice(None), slice(w // 2 - 20, w // 2 - 8)), (slice(None), slice(w // 2 + 8, w // 2 + 20))
    level = [float(tints[part][:, :, 0].mean()) for part in near]
    check('premise: the two colours are of one lightness', abs(level[0] - level[1]) < 0.1, f'{level}')
    acted = float((np.abs(got - tints)[near[0]][:, :, 1] > 0.05).mean())
    check('premise: and the pixels beside their border are smoothed', acted > 0.5, f'{acted:.2f}')
    drift = [float(got[part][:, :, 1].mean() - tints[part][:, :, 1].mean()) for part in near]
    check('a colour takes nothing from another of its own lightness', max(abs(v) for v in drift) < 0.3, f'{drift}')

    ramp = np.stack([30 + 0.05 * xs + 0.03 * ys, -10 + 0.04 * xs, 5 + 0.04 * ys], axis=2)
    gap = (_smoothed_lab(ramp) - ramp)[64:-64, 64:-64].reshape(-1, 3)
    check(
        'a ramp in each band is left where it was',
        np.abs(gap.mean(axis=0)).max() < 0.03 and np.abs(gap).max() < 0.2,
        f'mean {gap.mean(axis=0).round(3)}, most {np.abs(gap).max():.3f}',
    )

    wide = 930

    def kept(band: int, stretch: int, base: float, down: bool = False) -> float:
        wave = np.zeros((h, wide, 3), np.float32)
        wave[:, :, 0] = 60
        shape = np.sin(2 * np.pi * np.mgrid[0:h, 0:wide][0 if down else 1] / (200 * stretch)).astype(np.float32)
        wave[:, :, band] = base + shape
        got = _smoothed_lab(wave)[100:-100, 100:-100, band] - base
        return float((got * shape[100:-100, 100:-100]).mean() / (shape[100:-100, 100:-100] ** 2).mean())

    keeps = {(band, stretch): kept(band, stretch, base) for band, base in ((0, 60), (1, 4)) for stretch in (1, 2)}
    check(
        'a lightness wave 200 px long keeps most of its height, and loses some',
        0.8 < keeps[0, 1] < 0.95,
        f'{keeps[0, 1]:.3f}',
    )
    falls = kept(0, 1, 60, down=True)
    check('and as much when it runs down the page', abs(falls - keeps[0, 1]) < 0.02, f'{falls:.3f}')
    check(
        'a colour wave of that length loses more, colour being averaged further',
        0.55 < keeps[1, 1] < 0.8,
        f'{keeps[1, 1]:.3f}',
    )
    check('and one 400 px long keeps most of its height', keeps[1, 2] > 0.85, f'{keeps[1, 2]:.3f}')

    by, bx = np.mgrid[0:h, 0:wide].astype(np.float32)
    for band, name, cap in ((0, 'lightness', 2.5), (1, 'colour', 5.0)):
        bump = np.zeros((h, wide, 3), np.float32)
        bump[:, :, 0] = 60
        bump[:, :, band] += 7 * np.exp(-0.5 * (((by - 300) / 4) ** 2 + ((bx - 460) / 4) ** 2))
        most = float(np.abs(_smoothed_lab(bump) - bump)[:, :, band].max())
        check(f'{name} moves {cap} at the most', cap - 0.05 < most <= cap + 1e-3, f'{most:.3f}')

    noise = np.random.default_rng(2).normal(50, 12, (h, w, 3)).astype(np.float32)
    check('a page with nothing flat comes back as it came', np.array_equal(_smoothed_lab(noise), noise))
    white = np.zeros((h, w, 3), np.float32)
    white[:, :, 0] = 100
    check('and white stays white', np.abs(_smoothed_lab(white) - white).max() < 1e-4)

    base = profiles.PROFILES['kindle-colorsoft-1-2']
    off = dataclasses.replace(base, autocrop=False, auto_mono=False, palette=False)
    on = dataclasses.replace(off, deblock=True)
    src = _blocky_page(base.width, base.height)
    pages = [_rgb_of(pipeline.render_page(src, prof)[0]).astype(np.float32) for prof in (off, on)]
    luma = [a[96:800] @ np.array([0.299, 0.587, 0.114], np.float32) for a in pages]
    stepped = [_row_steps(a.mean(axis=1, keepdims=True), 16)[0] for a in luma]
    check('premise: without deblock a rendered fade steps on its block grid', stepped[0] > 0.8, f'{stepped[0]:.2f}')
    check('with it the steps are gone', stepped[1] < 0.4 * stepped[0], f'{stepped[1]:.2f} from {stepped[0]:.2f}')
    tinted = [_block_jump(a[96:800, :, 0] - a[96:800, :, 2], 32) for a in pages]
    check('and so are the colour blocks', tinted[1] < 0.5 * tinted[0], f'{tinted[1]:.2f} from {tinted[0]:.2f}')
    line = [float(a[base.height // 2 + 1 : base.height // 2 + 5].max()) for a in pages]
    check('the line across the page is as black as it was', line[0] == line[1], f'{line}')

    calls = []
    real = deblock.smooth_flats, pipeline._tone, pipeline._unsharp

    def noting(name: str, fn):
        def wrapper(im, *args, **kwargs):
            calls.append((name, im.interpretation, im.bands, im.format))
            return fn(im, *args, **kwargs)

        return wrapper

    with (
        mock.patch.object(deblock, 'smooth_flats', noting('smooth', real[0])),
        mock.patch.object(pipeline, '_tone', noting('tone', real[1])),
        mock.patch.object(pipeline, '_unsharp', noting('unsharp', real[2])),
    ):
        pipeline.render_page(src, on)
        with_it = list(calls)
        calls.clear()
        pipeline.render_page(src, off)
    check(
        'the page is smoothed as Lab, before the tone curve and the sharpening',
        [c[0] for c in with_it] == ['smooth', 'tone', 'unsharp'] and with_it[0][1:] == ('lab', 3, 'float'),
        f'{with_it}',
    )
    check('and not at all with deblock off', [c[0] for c in calls] == ['tone', 'unsharp'], f'{calls}')

    check(
        'a grey page on a deblock profile is the page it was',
        pipeline.render_page(fake_page(0), dataclasses.replace(base, deblock=True))
        == pipeline.render_page(fake_page(0), base),
    )
    check(
        'deblock is part of the render key',
        cache_mod.render_key('http://x/p/1', on, None) != cache_mod.render_key('http://x/p/1', off, None),
    )
    mono = profiles.PROFILES['kobo-clara-hd-2e-bw']
    check(
        'deblock on a profile with no colour page is refused', bool(_refusal(dataclasses.replace(mono, deblock=True)))
    )
    check('and taken on a colour one', not _refusal(on), _refusal(on))
    shipped = sorted(name for name, prof in profiles.PROFILES.items() if prof.deblock)
    check(
        'the Scribe Colorsoft webtoon profile ships with it, and no other',
        shipped == ['kindle-scribe-colorsoft-webtoon'],
        f'{shipped}',
    )
    scribe = profiles.PROFILES['kindle-scribe-colorsoft-webtoon']
    check('as a palette PNG', scribe.fmt == 'pngc' and scribe.palette, f'{scribe.fmt}')


def _episodes_cbz(episodes: int = 6, each: int = 5, sizes=None, folders: bool = True, deflate: bool = False) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED if deflate else zipfile.ZIP_STORED) as z:
        z.writestr('ComicInfo.xml', '<ComicInfo/>')
        for e in range(episodes):
            for i in range(each):
                w, h = (sizes or {}).get((e, i), (80, 200))
                a = np.full((h, w, 3), 255, np.uint8)
                a[20 : h - 20, 10 : w - 10] = ((40 + 30 * e) % 256, 90, (200 - 20 * i) % 256)
                page = pyvips.Image.new_from_memory(a.tobytes(), w, h, 3, 'uchar').jpegsave_buffer(Q=90)
                z.writestr(f'Episode {e + 1:02d}/{i:03d}.jpg' if folders else f'{e:02d}{i:03d}.jpg', page)
    return buf.getvalue()


class _Counted(io.BytesIO):
    def __init__(self, data: bytes):
        super().__init__(data)
        self.taken = 0
        self.exact = 0

    def read(self, size: int = -1) -> bytes:
        out = super().read(size)
        self.taken += len(out)
        return out

    def sample(self, offset: int, size: int) -> bytes:
        self.taken += size
        self.exact += 1
        return self.getvalue()[offset : offset + size]


def _part_pages(blob: bytes, prof: profiles.Profile, part) -> tuple[list[str], list[int]]:
    sources: list[int] = []
    out = b''.join(cbz.repack_iter(io.BytesIO(blob), prof, 2, sources=sources, part=part))
    return zipfile.ZipFile(io.BytesIO(out)).namelist(), sources


def check_parts_core() -> None:
    scribe = profiles.PROFILES['kindle-scribe-colorsoft-webtoon']

    def wanted(count: int, rows: float, per_mpx: int = 200_000) -> int:
        return max(1, math.ceil(count * rows * 1986 / 1e6 * per_mpx / 3.5e9))

    slice_ = [(940, 1835)]
    got = {count: webtoon.strip_parts(slice_, count, scribe) for count in (1, 2400, 2402, 4802, 4804, 9000)}
    check(
        'a strip goes out in as many parts as keep each under 3.5 GB',
        got == {count: wanted(count, 3670) for count in got} and got[2400] == 1 and got[2402] == 2 and got[4804] == 3,
        f'{got}',
    )
    as_webp = webtoon.strip_parts(slice_, 9000, dataclasses.replace(scribe, fmt='webpc'))
    check('and in fewer as WebP, which is smaller', as_webp == wanted(9000, 3670, 60_000) < got[9000], f'{as_webp}')
    narrow = webtoon.strip_parts([(700, 1000)], 8000, scribe)
    check(
        'slices too narrow to reach the panel are measured at twice their width, not at the width of the panel',
        narrow == wanted(8000, 2000) == 2 < wanted(8000, 1000 * 1986 / 700),
        f'{narrow}',
    )
    mixed = webtoon.strip_parts([(940, 1000), (940, 3000), (300, 100)], 7000, scribe)
    check(
        'and a mixed sample at the commonest width, each slice by its own shape',
        mixed == wanted(7000, (2000 + 6000 + 1880 * 100 / 300) / 3) == 3,
        f'{mixed}',
    )
    blind = webtoon.strip_parts([], 3000, scribe)
    check('with no slice measured, each is taken twice as tall as the panel is wide', blind == wanted(3000, 3972))
    check('and a strip of no slices is one part', webtoon.strip_parts(slice_, 0, scribe) == 1)

    def info(name: str, size: int) -> zipfile.ZipInfo:
        made = zipfile.ZipInfo(name)
        made.file_size = size
        return made

    flat = [info(f'{i:03d}.jpg', 100) for i in range(10)]
    check('pages of one size and one folder are cut evenly', cbz.split(flat, 2) == [0, 5, 10], f'{cbz.split(flat, 2)}')
    check('into three, as near even as whole pages go', cbz.split(flat, 3) == [0, 4, 7, 10], f'{cbz.split(flat, 3)}')
    heavy = [info(f'{i:03d}.jpg', 700 if i == 0 else 100) for i in range(4)]
    check('by the bytes of the pages, not their number', cbz.split(heavy, 2) == [0, 1, 4], f'{cbz.split(heavy, 2)}')
    episodes = [info(f'Episode {e}/{i:02d}.jpg', 100) for e, n in enumerate((3, 4, 3)) for i in range(n)]
    check(
        "a cut moves to an episode's end when one is within half a part",
        cbz.split(episodes, 2) == [0, 3, 10] and cbz.split(episodes, 3) == [0, 3, 7, 10],
        f'{cbz.split(episodes, 2)} {cbz.split(episodes, 3)}',
    )
    lopsided = [info(f'Episode {e}/{i:02d}.jpg', 100) for e, n in enumerate((1, 19)) for i in range(n)]
    check(
        'and stays where it fell when the nearest is further off',
        cbz.split(lopsided, 2) == [0, 10, 20],
        f'{cbz.split(lopsided, 2)}',
    )
    check('more parts than pages leaves the last ones empty', cbz.split(flat[:2], 4) == [0, 1, 1, 2, 2])

    tall = {(e, i): (80, 600) for e in range(6) for i in range(5)}
    for name, blob, rows in (
        ('stored', _episodes_cbz(), 200 * 160 / 80),
        ('deflated', _episodes_cbz(deflate=True), 200 * 160 / 80),
        ('three times as tall', _episodes_cbz(sizes=tall), 600 * 160 / 80),
    ):
        src = _Counted(blob)
        with mock.patch.object(webtoon, 'STRIP_PART_BYTES', 3_000_000):
            parts = cbz.parts_for(src, scribe)
        want = math.ceil(30 * rows * 1986 / 1e6 * 200_000 / 3_000_000)
        check(f'an archive of {name} slices is measured by their size', parts == want > 1, f'{parts}, wanted {want}')
    big = _episodes_cbz(episodes=40, each=10)
    src = _Counted(big)
    cbz.parts_for(src, scribe)
    check('from the heads of a dozen slices, not the archive', src.taken < len(big) / 4, f'{src.taken} of {len(big)}')
    check('asking a ranged source for the exact bytes of each head', src.exact == 24, f'{src.exact} exact reads')
    with mock.patch.object(webtoon, 'STRIP_PART_BYTES', 3_000_000):
        paged = cbz.parts_for(io.BytesIO(big), dataclasses.replace(scribe, reslice=False))
        recut = cbz.parts_for(io.BytesIO(big), scribe)
    check(
        'a profile that does not re-cut never splits what one that does would', paged == 1 < recut, f'{paged} {recut}'
    )
    junk = io.BytesIO()
    with zipfile.ZipFile(junk, 'w') as z:
        for i in range(30):
            z.writestr(f'{i:03d}.jpg', b'not a picture at all')
    with mock.patch.object(webtoon, 'STRIP_PART_BYTES', 3_000_000):
        unread = cbz.parts_for(junk, scribe)
    check(
        'slices that will not open are taken twice as tall as the panel is wide',
        unread == math.ceil(30 * 3972 * 1986 * 0.2 / 3_000_000),
    )

    mono = dataclasses.replace(profiles.PROFILES['kobo-clara-hd-2e-bw'], autocrop=False, strip_folio=False)
    blob = _episodes_cbz(episodes=3, each=2)
    whole = _part_pages(blob, mono, None)
    halves = [_part_pages(blob, mono, (k, 3)) for k in (1, 2, 3)]
    check('premise: the whole book holds six pages', whole[1] == [1, 2, 3, 4, 5, 6], f'{whole[1]}')
    check(
        'each part holds its own episode, numbered as the whole book numbers its pages',
        [h[1] for h in halves] == [[1, 2], [3, 4], [5, 6]],
        f'{[h[1] for h in halves]}',
    )
    check('and every entry that is not a page', all('ComicInfo.xml' in h[0] for h in halves), f'{halves[1][0]}')
    check('a part of one is the whole book', _part_pages(blob, mono, (1, 1))[1] == whole[1])
    bare = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(blob)) as src, zipfile.ZipFile(bare, 'w') as z:
        for name in src.namelist():
            if name != 'ComicInfo.xml':
                z.writestr(name, src.read(name))
    series = {'meta': {}, 'series': {'name': 'Long'}, 'numbers': {}}

    def described(part) -> etree._Element:
        made = cbz.repack_iter(
            io.BytesIO(bare.getvalue()), mono, 2, comicinfo=lambda sizes: kavita.render(series, '4', sizes), part=part
        )
        return etree.fromstring(zipfile.ZipFile(io.BytesIO(b''.join(made))).read('ComicInfo.xml'))

    own, volume = described((2, 3)), described(None)
    check(
        "a part's generated ComicInfo counts its own pages",
        own.findtext('PageCount') == '2' and len(own.find('Pages')) == 2 and volume.findtext('PageCount') == '6',
        f'{own.findtext("PageCount")} {volume.findtext("PageCount")}',
    )
    check(
        "and carries no Title, nor anything else the volume's does not",
        own.find('Title') is None and [e.tag for e in own] == [e.tag for e in volume],
        f'{[e.tag for e in own]}',
    )
    cover = fake_colour_page(400, 600)
    sources: list[int] = []
    out = b''.join(cbz.repack_iter(io.BytesIO(blob), mono, 2, cover=cover, sources=sources, part=(2, 3)))
    names = sorted(n for n in zipfile.ZipFile(io.BytesIO(out)).namelist() if n.endswith(_PAGE_SUFFIXES))
    check('a later part is led by the cover too', sources == [0, 3, 4] and len(names) == 3, f'{sources} {names}')
    strip = _strip_profile()
    cut = [_part_pages(_strip_cbz([900] * 6), strip, (k, 2))[1] for k in (1, 2)]
    check(
        'a strip is re-cut a part at a time, each page from a slice of its own part',
        cut[0] and cut[1] and set(cut[0]) <= {1, 2, 3} and set(cut[1]) <= {4, 5, 6} and 4 in cut[1],
        f'{cut}',
    )
    told: list[tuple[int, int]] = []
    long_strip = _strip_cbz([900] * 20, gutter=[(i, 450) for i in range(20)])
    b''.join(cbz.repack_iter(io.BytesIO(long_strip), strip, 2, progress=lambda d, t: told.append((d, t)), part=(2, 2)))
    total = told[0][1]
    check('premise: the second part of the strip holds about half its slices', 8 <= total <= 12, f'{total}')
    check(
        "its progress starts from its own first slice, not the volume's",
        told[0] == (0, total) and 0 < told[1][0] <= total // 2,
        f'{told[:3]}',
    )
    check(
        'and climbs to its own end',
        all(a[0] <= b[0] for a, b in itertools.pairwise(told))
        and told[-1] == (total, total)
        and all(t == total for _, t in told),
        f'{told}',
    )

    with mock.patch.object(cbz, 'CBZ_LIMIT', 20_000), mock.patch.object(cbz.log, 'warning') as warned:
        b''.join(cbz.repack_iter(io.BytesIO(blob), mono, 2))
    check(
        'a book past the size a reader opens is said to be',
        any('opens none' in str(c.args[0]) for c in warned.call_args_list),
    )
    with mock.patch.object(cbz.log, 'warning') as warned:
        b''.join(cbz.repack_iter(io.BytesIO(blob), mono, 2))
    check('and one under it is not', not warned.call_args_list, f'{warned.call_args_list}')


PARTS_FEED = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:pse="http://vaemendis.net/opds-pse/ns">
 <title>Long</title>
 <entry><title>Shelf</title><id>shelf</id>
  <link rel="subsection" type="application/atom+xml;profile=opds-catalog" href="/opds/v1.2/mid"/></entry>
 <entry><title>Vol 3</title><id>urn:vol:3</id>
  <link rel="http://opds-spec.org/image" type="image/jpeg" href="/opds/v1.2/books/7/thumbnail"/>
  <link rel="http://opds-spec.org/acquisition/open-access" type="application/x-cbz"
        href="/opds/v1.2/long/Vol%203.cbz" pse:count="4766"/>
  <link rel="__PSE_REL__" type="image/jpeg" href="/opds/v1.2/books/7/pages/{pageNumber}" pse:count="4766"/>
 </entry>
 <entry><title>Vol 4</title><id>urn:vol:4</id>
  <link rel="http://opds-spec.org/acquisition" type="application/x-cbz" href="/opds/v1.2/long/Vol%204.cbz"
        pse:count="120"/>
 </entry>
</feed>""".replace('__PSE_REL__', PSE_REL)

PARTS_JSON = {
    'metadata': {'title': 'Long'},
    'publications': [
        {
            'metadata': {'title': 'Vol 3', 'numberOfPages': 4766},
            'links': [
                {'rel': 'http://opds-spec.org/acquisition', 'type': 'application/zip', 'href': '/opds/v2/long/3.cbz'}
            ],
            'images': [{'href': '/opds/v2/long/3.jpg', 'type': 'image/jpeg'}],
        },
        {
            'metadata': {'title': 'Vol 4', 'numberOfPages': 120},
            'links': [
                {'rel': 'http://opds-spec.org/acquisition', 'type': 'application/zip', 'href': '/opds/v2/long/4.cbz'}
            ],
        },
    ],
    'groups': [
        {
            'metadata': {'title': 'More'},
            'publications': [
                {
                    'metadata': {'title': 'Vol 5', 'numberOfPages': 4766},
                    'links': [{'rel': ['http://opds-spec.org/acquisition/open-access'], 'href': '/opds/v2/long/5.cbz'}],
                }
            ],
        }
    ],
}


def check_parts_feed() -> None:
    asked: list = []

    def by_count(url: str, count: int) -> int:
        asked.append((url, count))
        return 2 if count > 1000 else 1

    def ctx(parts) -> rewrite.Ctx:
        return rewrite.Ctx(
            profile='kindle-scribe-colorsoft-webtoon',
            public_base='http://proxy.test',
            base_url='http://127.0.0.1:8899/opds/v1.2/catalog',
            parts=parts,
        )

    atom = '{http://www.w3.org/2005/Atom}'
    body = PARTS_FEED.encode()
    plain = rewrite.rewrite(body, ctx(None), None, False)
    split = rewrite.rewrite(body, ctx(by_count), None, False)
    entries = list(etree.fromstring(split).iter(f'{atom}entry'))
    titles = [e.findtext(f'{atom}title') for e in entries]
    check(
        'a book too long for one file is an entry for each part, in its place',
        titles == ['Shelf', 'Vol 3 (1 of 2)', 'Vol 3 (2 of 2)', 'Vol 4'],
        f'{titles}',
    )
    check(
        'the feed asks about each book by the URL the upstream gave and its page count',
        asked
        == [
            ('http://127.0.0.1:8899/opds/v1.2/long/Vol%203.cbz', 4766),
            ('http://127.0.0.1:8899/opds/v1.2/long/Vol%204.cbz', 120),
        ],
        f'{asked}',
    )
    ids = [e.findtext(f'{atom}id') for e in entries]
    check('each part has an id of its own', len(set(ids)) == len(ids), f'{ids}')
    hrefs = [[a.get('href') for a in e.iter(f'{atom}link') if rewrite.is_acquisition(a.get('rel'))] for e in entries]
    whole = re.search(r'http://proxy\.test/kindle-scribe-colorsoft-webtoon/dl/[\w-]+', plain.decode()).group(0)
    check(
        "and its download link is the book's, with the part it is",
        hrefs[1] == [f'{whole}?part=1&parts=2'] and hrefs[2] == [f'{whole}?part=2&parts=2'] and '?' not in hrefs[3][0],
        f'{hrefs[1:]}',
    )
    covers = [[a.get('href') for a in e.iter(f'{atom}link') if 'image' in (a.get('rel') or '')] for e in entries[1:3]]
    check("its cover is the book's, untouched", covers[0] == covers[1] and 'part=' not in covers[0][0], f'{covers}')
    check(
        'with nothing to ask, the feed is as it was',
        rewrite.rewrite(body, ctx(lambda *_: 1), None, False) == plain,
    )

    def titles_with(parts) -> list[str]:
        return [
            e.findtext(f'{atom}title')
            for e in etree.fromstring(rewrite.rewrite(body, ctx(parts), None, False)).iter(f'{atom}entry')
        ]

    def broken(*_) -> int:
        raise RuntimeError('no upstream')

    check('a count that cannot be had leaves the book whole', titles_with(broken) == ['Shelf', 'Vol 3', 'Vol 4'])
    check('so does one that is no number', titles_with(lambda *_: 2.5) == ['Shelf', 'Vol 3', 'Vol 4'])
    many = titles_with(lambda _url, count: 500 if count > 1000 else 1)
    check('no book is offered in more than 99 parts', many[1] == 'Vol 3 (1 of 99)' and len(many) == 101, f'{len(many)}')

    asked.clear()
    doc = json.loads(rewrite.rewrite(json.dumps(PARTS_JSON).encode(), ctx(by_count), None, False))
    listed = [p['metadata']['title'] for p in doc['publications']]
    grouped = [p['metadata']['title'] for p in doc['groups'][0]['publications']]
    check(
        'a JSON feed splits its publications the same way, in a group too',
        listed == ['Vol 3 (1 of 2)', 'Vol 3 (2 of 2)', 'Vol 4'] and grouped == ['Vol 5 (1 of 2)', 'Vol 5 (2 of 2)'],
        f'{listed} {grouped}',
    )
    links = [p['links'][0]['href'] for p in doc['publications']]
    check(
        'each with the part on its download link',
        links[0].endswith('?part=1&parts=2')
        and links[1].endswith('?part=2&parts=2')
        and '?' not in links[2]
        and links[0].split('?')[0] == links[1].split('?')[0],
        f'{links}',
    )
    check('and its cover untouched', 'part=' not in doc['publications'][0]['images'][0]['href'])
    check(
        "asked by the upstream's URL and numberOfPages",
        sorted(asked)
        == sorted(
            (f'http://127.0.0.1:8899/opds/v2/long/{n}.cbz', pages) for n, pages in ((3, 4766), (4, 120), (5, 4766))
        ),
        f'{asked}',
    )

    feed = web.parse(body, ctx(by_count))
    shown = [(i.title, i.href.partition('?')[2], i.kindle if 'part=' in i.href else None) for i in feed.items]
    check(
        'the browse page lists each part as a download of its own',
        shown
        == [
            ('Shelf', '', None),
            ('Vol 3 (1 of 2)', 'part=1&parts=2', None),
            ('Vol 3 (2 of 2)', 'part=2&parts=2', None),
            ('Vol 4', '', None),
        ],
        f'{shown}',
    )


_LONG_BODY = _episodes_cbz(episodes=4, each=3)
_LONG = {'requests': 0}


@upstream.get('/opds/v1.2/long/{name}')
def _long_file(request: Request, name: str):
    body = _LONG_BODY
    rng = request.headers.get('range')
    if name.startswith('whole') or not rng:
        return Response(
            body, media_type='application/x-cbz', headers={'content-disposition': 'attachment; filename="Long v3.cbz"'}
        )
    first, _, last = rng.partition('=')[2].partition('-')
    lo, hi = int(first), min(int(last) if last else len(body) - 1, len(body) - 1)
    if lo >= len(body) or lo > hi:
        return Response(status_code=416, headers={'content-range': f'bytes */{len(body)}'})
    _LONG['requests'] += 1
    return Response(
        body[lo : hi + 1],
        status_code=206,
        media_type='application/x-cbz',
        headers={
            'content-range': f'bytes {lo}-{hi}/{len(body)}',
            'content-disposition': 'attachment; filename="Long v3.cbz"',
        },
    )


@upstream.get('/opds/v1.2/long-feed')
def _long_feed():
    body = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<feed xmlns="http://www.w3.org/2005/Atom" xmlns:pse="http://vaemendis.net/opds-pse/ns"><title>Long</title>'
        '<entry><title>Long book</title><id>long</id>'
        '<link rel="http://opds-spec.org/acquisition" type="application/x-cbz" href="/opds/v1.2/long/a.cbz"'
        ' pse:count="5000"/></entry></feed>'
    )
    return Response(body, media_type='application/atom+xml;profile=opds-catalog')


async def check_parts_download(c) -> None:
    base = 'http://127.0.0.1:8899/opds/v1.2/long'
    scribe = profiles.PROFILES['kindle-scribe-colorsoft-webtoon']

    app_mod._parts.clear()
    check(
        'a profile that does not re-cut asks nothing',
        app_mod._parts_for(profiles.PROFILES['kobo-clara-hd-2e-bw'], {}) is None,
    )
    ask = app_mod._parts_for(scribe, {})
    _LONG['requests'] = 0
    short = await asyncio.to_thread(ask, f'{base}/a.cbz', 150)
    check('a book of few pages is one part, unmeasured', short == 1 and _LONG['requests'] == 0, f'{short} {_LONG}')
    with mock.patch.object(webtoon, 'STRIP_PART_BYTES', 1_500_000):
        first = await asyncio.to_thread(ask, f'{base}/a.cbz', 5000)
        fetched = _LONG['requests']
        again = await asyncio.to_thread(app_mod._parts_for(scribe, {}), f'{base}/a.cbz', 5000)
        want = math.ceil(12 * 400 * 1986 / 1e6 * 200_000 / 1_500_000)
        check(
            'a long one is measured from its archive, not its page count',
            first == want > 1 and fetched > 0,
            f'{first}, wanted {want}',
        )
        check('once: the answer is kept', again == first and _LONG['requests'] == fetched, f'{again} {_LONG}')
        other = await asyncio.to_thread(app_mod._parts_for(scribe, {}), f'{base}/whole.cbz', 5000)
        guess = math.ceil(5000 * 3972 * 1986 / 1e6 * 200_000 / 1_500_000)
        check(
            'an archive that cannot be read in ranges is judged by its page count',
            other == guess,
            f'{other}, wanted {guess}',
        )
        check('and that is not kept', ('kindle-scribe-colorsoft-webtoon', f'{base}/whole.cbz') not in app_mod._parts)
        hurried = app_mod._parts_for(scribe, {})
        with mock.patch.object(app_mod, 'PARTS_BUDGET', 0.0):
            _LONG['requests'] = 0
            late = await asyncio.to_thread(hurried, f'{base}/b.cbz', 5000)
        check(
            'nor is anything measured once a feed has spent its time',
            late == guess and _LONG['requests'] == 0,
            f'{late} {_LONG}',
        )
    app_mod._parts.clear()

    mono = 'kobo-clara-hd-2e-bw'
    tok = encode_token(f'{base}/a.cbz')

    async def pages_of(query: str, profile: str = mono):
        r = await _get(c, f'/{profile}/dl/{tok}{query}')
        if r.status_code != 200:
            return r.status_code, None, None
        names = zipfile.ZipFile(io.BytesIO(r.content)).namelist()
        return (
            r.status_code,
            sorted(n for n in names if n.endswith(_PAGE_SUFFIXES)),
            r.headers.get('content-disposition'),
        )

    whole = await pages_of('')
    one, two = await pages_of('?part=1&parts=2'), await pages_of('?part=2&parts=2')
    check('premise: the whole book has twelve pages', whole[0] == 200 and len(whole[1]) == 12, f'{whole[0]} {whole[1]}')
    check('a download of one part holds that part', len(one[1]) == 6 and len(two[1]) == 6, f'{one[1]} {two[1]}')
    check(
        'and is named for it, as the whole book is not',
        one[2] == 'attachment; filename="Long v3 (1 of 2).cbz"'
        and two[2] == 'attachment; filename="Long v3 (2 of 2).cbz"'
        and whole[2] == 'attachment; filename="Long v3.cbz"',
        f'{one[2]} {two[2]} {whole[2]}',
    )
    check('a part of one is the whole book, name and all', (await pages_of('?part=1&parts=1'))[1:] == whole[1:])
    unranged = encode_token(f'{base}/whole.cbz')
    r = await _get(c, f'/{mono}/dl/{unranged}?part=2&parts=2')
    names = [n for n in zipfile.ZipFile(io.BytesIO(r.content)).namelist() if n.endswith(_PAGE_SUFFIXES)]
    check(
        'an archive fetched whole is split the same',
        r.status_code == 200 and len(names) == 6,
        f'{r.status_code} {names}',
    )
    for query in (
        '?part=0&parts=2',
        '?part=3&parts=2',
        '?part=1&parts=100',
        '?part=1',
        '?parts=2',
        '?part=x&parts=2',
        '?part=1&parts=-2',
        '?part=%D9%A1&parts=2',
    ):
        got = await pages_of(query)
        check(f'{query} is no part of any book', got[0] == 400, f'{got[0]}')
    for name, part, want in (
        ('Long v3.cbz', (2, 3), 'Long v3 (2 of 3).cbz'),
        ('bare', (1, 2), 'bare (1 of 2)'),
        ('.cbz', (1, 2), '.cbz (1 of 2)'),
        ('a.b.zip', None, 'a.b.zip'),
    ):
        got = app_mod._part_name(name, part)
        check(f'part {part} of {name} is named {want}', got == want, got)

    feed_tok = encode_token('http://127.0.0.1:8899/opds/v1.2/long-feed')
    with mock.patch.object(webtoon, 'STRIP_PART_BYTES', 1_500_000):
        cut = (await _get(c, f'/kindle-scribe-colorsoft-webtoon/f/{feed_tok}')).text
        paged = (await _get(c, f'/kindle-scribe-colorsoft/f/{feed_tok}')).text
        page = (await _get(c, f'/kindle-scribe-colorsoft-webtoon/b/{feed_tok}')).text
    check(
        'a feed on a profile that re-cuts offers a long book in parts',
        'Long book (1 of 2)' in cut and 'Long book (2 of 2)' in cut and cut.count('part=2&amp;parts=2') == 1,
        cut[-400:],
    )
    check('on any other profile it is one book', 'Long book</title>' in paged and 'part=' not in paged, paged[-300:])
    check('and so does the browse page', 'Long book (1 of 2)' in page and 'part=2&amp;parts=2' in page, page[-300:])
    app_mod._parts.clear()


def _png_chunks(png: bytes) -> list[tuple[bytes, bytes]]:
    chunks, at = [], 8
    while at < len(png):
        size, kind = struct.unpack('>I4s', png[at : at + 8])
        chunks.append((kind, png[at + 8 : at + 8 + size]))
        at += 12 + size
    return chunks


def _indexed_png(idx: np.ndarray, palette: np.ndarray, filters: np.ndarray | None = None) -> bytes:
    h, w = idx.shape
    rows = np.zeros((h, w + 1), np.uint8)
    rows[:, 1:] = idx
    if filters is not None:
        rows[:, 0] = filters

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))

    return (
        b'\x89PNG\r\n\x1a\n'
        + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 3, 0, 0, 0))
        + chunk(b'PLTE', np.asarray(palette, np.uint8).tobytes())
        + chunk(b'IDAT', zlib.compress(rows.tobytes()))
        + chunk(b'IEND', b'')
    )


def _indices_of(png: bytes) -> tuple[np.ndarray, np.ndarray]:
    chunks = _png_chunks(png)
    w, h = struct.unpack('>II', dict(chunks)[b'IHDR'][:8])
    rows = np.frombuffer(zlib.decompress(b''.join(d for k, d in chunks if k == b'IDAT')), np.uint8).reshape(h, w + 1)
    return rows, np.frombuffer(dict(chunks)[b'PLTE'], np.uint8).reshape(-1, 3)


def _rgb_of(png: bytes) -> np.ndarray:
    im = pyvips.Image.new_from_buffer(png, '')
    return np.ndarray(buffer=im.write_to_memory(), dtype=np.uint8, shape=(im.height, im.width, im.bands))[:, :, :3]


def _shipped(job, prof: profiles.Profile) -> np.ndarray:
    return _rgb_of(cbz._render(job, prof)[0])


def _uniform(pixels: np.ndarray):
    values = np.unique(pixels.reshape(-1, pixels.shape[-1]), axis=0)
    return tuple(int(v) for v in values[0]) if len(values) == 1 else None


def _sides(a: np.ndarray):
    return _uniform(np.concatenate([a[:, :4], a[:, -4:]], axis=1))


def check_palette_pin() -> None:
    palette = np.array(
        [(255, 255, 255), (251, 255, 255), (0, 0, 0), (6, 0, 0), (254, 254, 254), (200, 30, 30), (255, 120, 0)]
        + [(16 * i, 90, 255 - 16 * i) for i in range(9)],
        np.uint8,
    )
    h, w = 120, 200
    src = np.zeros((h, w, 3), np.uint8)
    idx = np.zeros((h, w), np.uint8)
    regions = {
        'white': ((slice(0, 60), slice(0, 50)), (255, 255, 255), (0, 1)),
        'black': ((slice(0, 60), slice(50, 100)), (0, 0, 0), (2, 3)),
        'near-white': ((slice(0, 60), slice(100, 150)), (254, 254, 254), (4, 1)),
        'orange': ((slice(0, 60), slice(150, 200)), (255, 120, 0), (6, 1)),
        'red': ((slice(60, 120), slice(0, 40)), (200, 30, 30), (5, 5)),
        'yellow': ((slice(60, 120), slice(40, 80)), (255, 255, 0), (6, 1)),
        'cyan': ((slice(60, 120), slice(80, 120)), (0, 255, 255), (1, 7)),
        'dark blue': ((slice(60, 120), slice(120, 160)), (0, 0, 90), (3, 7)),
        'dark red': ((slice(60, 120), slice(160, 200)), (90, 0, 0), (3, 5)),
    }
    checker = (np.add.outer(np.arange(h), np.arange(w)) % 2).astype(bool)
    for where, colour, (even, odd) in regions.values():
        src[where] = colour
        idx[where] = np.where(checker[where], odd, even)
    before, kept_palette = palette[idx], palette.copy()
    white_at, black_at = (src == 255).all(axis=2), (src == 0).all(axis=2)
    masks = pipeline._extremes(src)
    check(
        'the masks hold every pixel pure white or pure black in all three bands, and no other',
        np.array_equal(masks.get(255), white_at) and np.array_equal(masks.get(0), black_at),
    )
    masks = {255: white_at, 0: black_at}
    pinned = idx.copy()
    pipeline._pin_extremes(pinned, palette, masks)
    after = palette[pinned]
    check(
        'premise: half the white and half the black of the source come back off-white and off-black',
        (before[white_at] != 255).any(axis=1).sum() == white_at.sum() // 2
        and (before[black_at] != 0).any(axis=1).sum() == black_at.sum() // 2,
    )
    check(
        "pinning sends every pure white and pure black pixel of the source to the palette's own",
        (after[white_at] == 255).all() and (after[black_at] == 0).all(),
        f'{int((after[white_at] != 255).any(axis=1).sum())} white and '
        f'{int((after[black_at] != 0).any(axis=1).sum())} black still off',
    )
    rest = ~white_at & ~black_at
    check(
        'and leaves every other pixel as the quantiser chose',
        np.array_equal(after[rest], before[rest]),
        f'{int((after[rest] != before[rest]).any(axis=1).sum())} other pixels moved',
    )
    check('and the palette as it was', np.array_equal(palette, kept_palette))
    again = pinned.copy()
    pipeline._pin_extremes(again, palette, masks)
    check('a page pinned once has nothing left to pin', np.array_equal(again, pinned))
    no_white = palette.copy()
    no_white[0] = (250, 250, 250)
    kept = idx.copy()
    pipeline._pin_extremes(kept, no_white, masks)
    check(
        'with no pure white in the palette white is left as it was, and black is still pinned',
        np.array_equal(kept[white_at], idx[white_at]) and (no_white[kept][black_at] == 0).all(),
    )

    png = pipeline._palette_png(pinned, palette, 6)
    rows, written = _indices_of(png)
    head = dict(_png_chunks(png))[b'IHDR']
    check(
        'the palette PNG holds 8-bit indices, every row unfiltered',
        head[8:10] == bytes([8, 3]) and not rows[:, 0].any(),
        f'{head[8:10]!r}, {int(rows[:, 0].astype(bool).sum())} filtered rows',
    )
    check(
        'exactly the indices and the palette it was handed',
        np.array_equal(rows[:, 1:], pinned) and np.array_equal(written, palette),
    )
    check('and it decodes to the colours they name', np.array_equal(_rgb_of(png), palette[pinned]))

    prof = profiles.PROFILES['kindle-colorsoft-1-2']
    page = pyvips.Image.new_from_buffer(_rich_colour_page(), '')
    a = np.ndarray(buffer=page.write_to_memory(), dtype=np.uint8, shape=(page.height, page.width, 3)).copy()
    a[800:1000, 100:800] = 255
    page_png = pyvips.Image.new_from_memory(a.tobytes(), page.width, page.height, 3, 'uchar').pngsave_buffer()
    real = pipeline._quantise
    seen: dict = {}

    def faulty(rgba, colours, effort, fixed=()):
        got, pal = real(rgba, colours, effort, fixed)
        got = got.copy()
        shown = rgba[..., :3]
        cells = (np.add.outer(np.arange(got.shape[0]), np.arange(got.shape[1])) % 2).astype(bool)
        moved = np.zeros(cells.shape, bool)
        for level in (255, 0):
            own = np.flatnonzero((pal == level).all(axis=1))
            near = np.argsort(np.abs(pal.astype(int) - level).sum(axis=1))
            other = next(i for i in near if not (pal[i] == level).all())
            hit = (shown == level).all(axis=2) & cells
            if len(own):
                got[hit] = other
                moved |= hit
                seen[level] = int(hit.sum())
        seen['moved'], seen['shown'], seen['cast'] = moved, shown.copy(), pal[got]
        seen['size'] = len(_indexed_png(got, pal))
        return got, pal

    with mock.patch.object(pipeline, '_quantise', faulty):
        out, _ = pipeline.render_page(page_png, prof)
    moved = seen.get('moved', np.zeros((1, 1), bool))
    check(
        'premise: a colour page with white and black in it, its quantiser made to cast them',
        seen.get(255, 0) > 10_000
        and seen.get(0, 0) > 10_000
        and (seen['cast'][moved] != seen['shown'][moved]).any(axis=1).all(),
        f'{seen.get(255, 0)} white and {seen.get(0, 0)} black pixels cast',
    )
    got = _rgb_of(out)
    pure = (seen['shown'] == 255).all(axis=2) | (seen['shown'] == 0).all(axis=2)
    check(
        'a rendered colour page ships its pure white and pure black as they were',
        np.array_equal(got[pure], seen['shown'][pure]),
        f'{int((got[pure] != seen["shown"][pure]).any(axis=1).sum())} still off',
    )
    check('and every other pixel as the quantiser left it', np.array_equal(got[~pure], seen['cast'][~pure]))
    check(
        'compressed as tightly as the quantiser output it mends',
        len(out) <= 1.02 * seen['size'],
        f'{len(out) // 1024} kB against {seen["size"] // 1024} kB',
    )


def _liq_plain(value):
    ffi = pipeline.liq_ffi
    if isinstance(value, ffi.CData) and ffi.typeof(value).kind == 'struct':
        return tuple(getattr(value, field) for field, _ in ffi.typeof(value).fields)
    return value


class _Recording:
    def __init__(self, lib, fail: str = '') -> None:
        self.lib, self.fail, self.calls = lib, fail, []

    def __getattr__(self, name: str):
        target = getattr(self.lib, name)
        if not callable(target):
            return target

        def call(*args):
            self.calls.append((name, tuple(_liq_plain(a) for a in args[1:])))
            if name == self.fail:
                return self.lib.LIQ_OUT_OF_MEMORY
            return target(*args)

        return call


def check_palette_quantiser() -> None:
    prof = dataclasses.replace(profiles.PROFILES['kindle-colorsoft-1-2'], png_effort=4, palette_colours=16)
    src = _rich_colour_page()
    told = _Recording(pipeline.liq)
    with mock.patch.object(pipeline, 'liq', told):
        out, ctype = pipeline.render_page(src, prof)
    names = [name for name, _ in told.calls]
    last = dict(told.calls)
    check("the palette PNG is libimagequant's", ctype == 'image/png' and 'liq_image_quantize' in names, f'{names}')
    check('at speed 11 less png_effort', last.get('liq_set_speed') == (7,), f'{last.get("liq_set_speed")}')
    check(
        'with palette_colours as the most colours it may use, and the page uses no more',
        last.get('liq_set_max_colors') == (16,) and len(_indices_of(out)[1]) <= 16,
        f'{last.get("liq_set_max_colors")}, {len(_indices_of(out)[1])} entries',
    )
    check('dithered at 0.7', last.get('liq_set_dithering_level') == (0.7,), f'{last.get("liq_set_dithering_level")}')
    check(
        'and everything it made is freed once',
        all(names.count(n) == 1 for n in ('liq_result_destroy', 'liq_image_destroy', 'liq_attr_destroy')),
        f'{[n for n in names if n.endswith("destroy")]}',
    )
    rng = np.random.default_rng(174)
    for level, label, low, high, side in ((0, 'black', 0, 5, 240), (255, 'white', 240, 256, 480)):
        rgb = rng.integers(low, high, (side, side, 3), dtype=np.uint8)
        rgb[:, side // 2 :] = rng.integers(40, 220, (side, side - side // 2, 3), dtype=np.uint8)
        rgba = np.dstack([rgb, np.full((side, side), 255, np.uint8)])
        pure = (rgb == level).all(axis=2)
        _, loose = pipeline._quantise(rgba, 256, 6)
        _, held = pipeline._quantise(rgba, 256, 6, (level,))
        check(
            f'premise: pure {label} amid near-{label} noise, quantised as it comes, has no palette entry of its own',
            pure.sum() >= 10 and not (loose == level).all(axis=1).any(),
            f'{int(pure.sum())} pure pixels',
        )
        check(f'reserved, pure {label} has one', (held == level).all(axis=1).any())
    shown: list = []
    real = pipeline._quantise

    def spy(rgba, colours, effort, fixed=()):
        shown.append(rgba[..., :3].copy())
        return real(rgba, colours, effort, fixed)

    yy, xx = np.mgrid[0:600, 0:400]
    mid = np.dstack([90 + 60 * xx / 400, 80 + 70 * yy / 600, 140 - 40 * xx / 400]).astype(np.uint8)
    ends = mid.copy()
    ends[100:200, 50:350], ends[350:450, 50:350] = 255, 0
    pages = {
        name: pyvips.Image.new_from_memory(a.tobytes(), 400, 600, 3, 'uchar').pngsave_buffer()
        for name, a in (('ends', ends), ('mid', mid))
    }
    plain = profiles.PROFILES['kindle-colorsoft-1-2']
    added = {}
    for name, page in pages.items():
        told = _Recording(pipeline.liq)
        with mock.patch.object(pipeline, '_quantise', spy), mock.patch.object(pipeline, 'liq', told):
            out, _ = pipeline.render_page(page, plain)
        added[name] = ([args[0] for n, args in told.calls if n == 'liq_image_add_fixed_color'], out)
    has = [tuple(lvl for lvl in (255, 0) if (s == lvl).all(axis=2).any()) for s in shown]
    check(
        'premise: one page reaches the quantiser with pure white and black in it, the other with neither',
        has == [(255, 0), ()],
        f'{has}',
    )
    check(
        'pure white and pure black are reserved in the palette of a page that has them, and of no other',
        added['ends'][0] == [(255, 255, 255, 255), (0, 0, 0, 255)] and added['mid'][0] == [],
        f'{added["ends"][0]} / {added["mid"][0]}',
    )
    entries = _indices_of(added['ends'][1])[1]
    check(
        'and that page ships them pure',
        (entries == 255).all(axis=1).any()
        and (entries == 0).all(axis=1).any()
        and all((_rgb_of(added['ends'][1])[(shown[0] == lvl).all(axis=2)] == lvl).all() for lvl in (255, 0)),
    )
    failing = _Recording(pipeline.liq, fail='liq_image_quantize')
    with mock.patch.object(pipeline, 'liq', failing):
        try:
            pipeline.render_page(src, prof)
            outcome = 'rendered'
        except pipeline.RenderFailed:
            outcome = 'RenderFailed'
        except Exception as exc:
            outcome = type(exc).__name__
    names = [name for name, _ in failing.calls]
    check('a quantiser that fails is a page that will not render, not a crash', outcome == 'RenderFailed', outcome)
    check(
        'and what was made before it failed is still freed',
        names.count('liq_image_destroy') == 1
        and names.count('liq_attr_destroy') == 1
        and 'liq_result_destroy' not in names,
        f'{[n for n in names if n.endswith("destroy")]}',
    )


def check_colour_pad_ring() -> None:
    import collections

    prof = profiles.PROFILES['kindle-colorsoft-1-2']
    tw, th = prof.width, round(prof.width * prof.aspect)

    w, h = 900, 1000
    yy, xx = np.mgrid[0:h, 0:w]
    r = (40 + 200 * xx / w).astype(np.uint8)
    g = (30 + 200 * yy / h).astype(np.uint8)
    b = (220 - 150 * xx / w).astype(np.uint8)
    rgb = np.dstack([r, g, b])
    rgb[::3, ::3] = [255, 40, 90]
    src = pyvips.Image.new_from_memory(np.ascontiguousarray(rgb).tobytes(), w, h, 3, 'uchar')
    blob = src.pngsave_buffer()

    chroma = pipeline._chroma_of(pipeline.open_image(blob).autorot())
    check(
        'the probe page is routed to the colour path',
        chroma >= prof.mono_chroma_threshold,
        f'chroma {chroma:.1f}, threshold {prof.mono_chroma_threshold}',
    )
    cx, cy, cw, ch = pipeline._geometry(blob, prof, tw, th, mono=False).content
    check(
        'the probe page really is padded',
        (cw, ch) != (tw, th),
        f'content {cw}x{ch} fills {tw}x{th}',
    )

    out, _mime = pipeline.render_page(blob, prof)
    im = pyvips.Image.new_from_buffer(out, '')
    a = np.ndarray(buffer=im.write_to_memory(), dtype=np.uint8, shape=(im.height, im.width, im.bands))
    mask = np.ones(a.shape[:2], bool)
    mask[cy : cy + ch, cx : cx + cw] = False
    pad = a[mask]
    modal = collections.Counter(map(tuple, pad)).most_common(1)[0][0]
    off = ~np.all(pad == np.array(modal), axis=1)
    frac = off.sum() / max(mask.sum(), 1)

    ys, xs = np.nonzero(mask)
    dx = np.maximum(np.maximum(cx - xs, xs - (cx + cw - 1)), 0)
    dy = np.maximum(np.maximum(cy - ys, ys - (cy + ch - 1)), 0)
    depth = int(np.maximum(dx, dy)[off].max()) if off.any() else 0

    check(
        'colour pad contamination stays within a few pixels of the edge',
        depth <= 3,
        f'reaches {depth} px into a pad {max(cx, cy)} px deep',
    )
    check(
        'colour pad contamination stays under 1% of the pad',
        frac < 0.01,
        f'{frac:.3%} of {mask.sum()} pad pixels',
    )
    mono_out, _ = pipeline.render_page(blob, profiles.PROFILES['kobo-clara-hd-2e-bw'])
    mi = pyvips.Image.new_from_buffer(mono_out, '')
    ma = np.ndarray(buffer=mi.write_to_memory(), dtype=np.uint8, shape=(mi.height, mi.width))
    mcx, mcy, mcw, mch = pipeline._geometry(
        blob, profiles.PROFILES['kobo-clara-hd-2e-bw'], 1072, 1448, mono=True
    ).content
    mm = np.ones(ma.shape, bool)
    mm[mcy : mcy + mch, mcx : mcx + mcw] = False
    check(
        'the mono pad has no contamination at all',
        not mm.any() or len(np.unique(ma[mm])) == 1,
        f'{len(np.unique(ma[mm])) if mm.any() else 1} values',
    )


def _margined(above=(), below=(), grey: bool = False) -> bytes:
    rng = np.random.default_rng(210)
    if grey:
        art = np.repeat(rng.integers(68, 188, (1000, 600, 1)), 3, axis=2)
    else:
        art = np.clip(np.array([60, 90, 200]) + rng.integers(-60, 61, (1000, 600, 3)), 0, 255)
    bands = [[np.full((rows, 600, 3), colour) for rows, colour in side] for side in (above, below)]
    a = np.concatenate([*bands[0], art, *bands[1]]).astype(np.uint8)
    return pyvips.Image.new_from_memory(a.tobytes(), 600, a.shape[0], 3, 'uchar').pngsave_buffer()


def _pad_colours(blob: bytes, prof: profiles.Profile, **kwargs) -> list:
    import collections

    out, _ = pipeline.render_page(blob, prof, **kwargs)
    im = pyvips.Image.new_from_buffer(out, '')
    a = np.ndarray(buffer=im.write_to_memory(), dtype=np.uint8, shape=(im.height, im.width, im.bands))
    cx, cy, cw, ch = pipeline._geometry(blob, prof, prof.width, prof.height, mono=im.bands == 1).content
    mask = np.ones(a.shape[:2], bool)
    mask[cy : cy + ch, cx : cx + cw] = False
    return [colour for colour, _ in collections.Counter(map(tuple, a[mask].tolist())).most_common()]


def check_cut_margin_pad() -> None:
    prof = profiles.PROFILES['kindle-colorsoft-1-2']
    near_white, near_black, cream = (247, 250, 252), (8, 5, 10), (253, 249, 232)

    def pad(**kwargs) -> list:
        return _pad_colours(_margined(**kwargs), prof)

    def bluish(found: list) -> bool:
        return found[0][2] - found[0][0] > 100

    got = pad()
    check('premise: with no margin cut, the blue art pads in its own border colour', bluish(got), f'{got[:2]}')

    def top(*bands) -> int | None:
        box = pipeline._autocrop_box(pipeline.open_image(_margined(above=bands)).colourspace('b-w').copy_memory(), prof)
        return box and box[1]

    got = pad(above=[(60, near_white)])
    check(
        'a colour page whose cut margin was white pads pure white, every pixel', got == [(255, 255, 255)], f'{got[:2]}'
    )
    got = pad(above=[(60, near_black)])
    check('one whose cut margin was black pads pure black, every pixel', got == [(0, 0, 0)], f'{got[:2]}')
    got = pad(above=[(60, cream)])
    check(
        'one whose cut margin was cream pads cream, one colour in every pixel',
        len(got) == 1 and got[0] != (255, 255, 255) and got[0][0] >= got[0][1] > got[0][2] + 12,
        f'{got[:2]}',
    )
    got = pad(above=[(60, near_white)], below=[(80, near_black)])
    check('a page cut white above and black below keeps its border colour', bluish(got), f'{got[:2]}')
    edged = [(4, near_black), (40, near_white)]
    check(
        "premise: autocrop cuts a white margin together with the scan's dark line along its edge",
        (top(*edged) or 0) >= 42,
        f'cut to row {top(*edged)}',
    )
    got = pad(above=edged)
    check('and that margin pads white, its median, not the grey of its mean', got == [(255, 255, 255)], f'{got[:2]}')

    thin, wider = top((5, near_white)), top((6, near_white))
    check(
        'premise: autocrop cuts 3 rows of a 5-row white edge and 4 of a 6-row one',
        (thin, wider) == (3, 4),
        f'{thin}, {wider}',
    )
    got = pad(above=[(5, near_white)])
    check('a cut of 3 rows is no margin: the page keeps its border colour', bluish(got), f'{got[:2]}')
    got = pad(above=[(6, near_white)])
    check('a cut of 4 rows is one: the page pads white', got == [(255, 255, 255)], f'{got[:2]}')

    got = _pad_colours(_margined(above=[(60, near_black)]), dataclasses.replace(prof, colour_pad='mono'))
    check(
        'a profile that pads mono still pads by the sides, white beside noisy art, whatever was cut',
        got == [(255, 255, 255)],
        f'{got[:2]}',
    )
    got = _pad_colours(_margined(above=[(60, near_black)], grey=True), prof)
    check('and so does a grey page on a colour profile, which renders mono', got == [(255,)], f'{got[:2]}')

    told = _Recording(pipeline.liq)
    with mock.patch.object(pipeline, 'liq', told):
        got = _pad_colours(_margined(), prof, pad_level=(242.0, 242.0, 242.0))
    fixed = [args[0] for name, args in told.calls if name == 'liq_image_add_fixed_color']
    check('premise: a pad of grey 242 comes out of the colour pass pure white', got == [(255, 255, 255)], f'{got[:2]}')
    check(
        'a colour pad shown pure white is reserved in the palette once, not twice',
        fixed.count((255, 255, 255, 255)) == 1,
        f'{fixed}',
    )


def check_webtoon_pad() -> None:
    strip = _strip_profile()
    paged = dataclasses.replace(profiles.PROFILES['kindle-colorsoft-1-2'], auto_mono=False)
    mono = profiles.PROFILES['kobo-clara-hd-2e-bw']
    limit = round(strip.width * strip.aspect)
    check(
        'every webtoon profile pads as a mono page does',
        all(p.colour_pad == 'mono' for p in profiles.PROFILES.values() if p.reslice),
    )
    check(
        'and every paged profile keeps the border colour',
        all(p.colour_pad == 'border' for p in profiles.PROFILES.values() if not p.reslice),
    )

    rng = np.random.default_rng(11)

    def page(w: int, h: int, side) -> np.ndarray:
        a = np.full((h, w, 3), (240, 170, 60), np.uint8)
        for cols in (slice(0, 60), slice(w - 60, w)):
            a[:, cols] = rng.integers(0, 256, (h, 60, 3), dtype=np.uint8) if side is None else side
        return a

    def pad_of(blob: bytes, cols: int):
        im = pyvips.Image.new_from_buffer(blob, '')
        a = np.ndarray(buffer=im.write_to_memory(), dtype=np.uint8, shape=(im.height, im.width, im.bands))
        edge = np.concatenate([a[:, :cols], a[:, -cols:]], axis=1).reshape(-1, im.bands)
        values = np.unique(edge, axis=0)
        return tuple(int(v) for v in values[0]) if len(values) == 1 else None

    cases = (
        ('dark grey', (90, 90, 90), 0, True),
        ('light grey', (170, 170, 170), 255, True),
        ('flat red', (200, 60, 60), 0, True),
        ('flat pink', (250, 190, 190), 255, True),
        ('busy', None, 255, True),
        ('black', (8, 8, 8), 0, False),
    )
    for label, side, level, differs in cases:
        tall = page(strip.width, round(limit * 1.6), side)
        blob = pyvips.Image.new_from_memory(tall.tobytes(), tall.shape[1], tall.shape[0], 3, 'uchar').pngsave_buffer()
        want = (level,) * 3

        got, _ = cbz._render(('tile', 1, 'x.png', tall, (None, None), 'top'), strip)
        check(f'a page past the fold with {label} sides pads {level}', pad_of(got, 100) == want, f'{pad_of(got, 100)}')

        ref, _ = pipeline.render_page(blob, mono)
        check(
            f'premise: a mono page with {label} sides pads {level}', pad_of(ref, 100) == (level,), f'{pad_of(ref, 100)}'
        )

        if differs:
            ctl, _ = pipeline.render_page(blob, paged)
            check(
                f'premise: the border rule would pad {label} sides otherwise',
                len(pad_of(ctl, 100) or ()) == 3 and pad_of(ctl, 100) != want,
                f'{pad_of(ctl, 100)}',
            )

        cover = page(800, 1200, side)
        cblob = pyvips.Image.new_from_memory(cover.tobytes(), 800, 1200, 3, 'uchar').pngsave_buffer()
        got, _ = pipeline.render_page(cblob, profiles.embedded_cover_for(strip))
        check(f'a prepended cover with {label} sides pads {level}', pad_of(got, 40) == want, f'{pad_of(got, 40)}')


def check_gutter_pad() -> None:
    p = _strip_profile()
    limit, scale = p.height, p.width / 800
    black, white = (6, 6, 8), (255, 255, 255)
    ink, paper = (0, 0, 0), (255, 255, 255)

    def at(frac: float) -> int:
        return round(frac * limit / scale)

    def pages(blob: bytes) -> list:
        return list(_tiles(blob, p))

    def flat_sided(gutters) -> bytes:
        a = np.full((2560, 800, 3), (240, 238, 232), np.uint8)
        yy, xx = np.mgrid[0:2560, 0:800]
        a[(yy // 5 + xx // 5) % 3 == 0] = (60, 90, 200)
        a[:, :40] = a[:, -40:] = (20, 20, 20)
        for row, depth, colour in gutters:
            a[row : row + depth] = colour
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w') as z:
            z.writestr('0000.png', pyvips.Image.new_from_memory(a.tobytes(), 800, 2560, 3, 'uchar').pngsave_buffer())
        return buf.getvalue()

    past_fold = (
        (
            'busy sides between black gutters',
            _strip_cbz([1280, 1280], gutter=[(0, 0, 16, black), (0, at(1.05), 150, black)]),
            paper,
            ink,
        ),
        ('dark, flat sides between white gutters', flat_sided([(0, 16, white), (at(1.05), 150, white)]), ink, paper),
        (
            'busy sides between a white gutter and a black one',
            _strip_cbz([1280, 1280], gutter=[(0, 0, 16), (0, at(1.05), 150, black)]),
            paper,
            paper,
        ),
    )
    for label, blob, today, want in past_fold:
        job = pages(blob)[0]
        check(f'premise: the page with {label} runs past the fold', len(job[3]) > limit, f'{len(job[3])} rows')
        alone = _sides(_shipped((*job[:4], (None, None), job[5]), p))
        check(f'premise: its sides alone would pad it {today}', alone == today, f'{alone}')
        got = _sides(_shipped(job, p))
        check(f'a page past the fold with {label} is padded {want}', got == want, f'{got}')

    def short_page(label, job, want):
        a = _shipped(job, p)
        check(f'premise: {label} is shorter than the screen', len(job[3]) < limit, f'{len(job[3])} rows')
        check(f'{label} ships at exactly the screen', a.shape[:2] == (limit, p.width), f'{a.shape[1]}x{a.shape[0]}')
        got = _uniform(a[len(job[3]) :])
        check(f'{label} is padded below in {want}', got == want, f'{got}')
        check(f'and {label} opens on its own top, not on its pad', bool((a[0] != want).any()))

    def topped_page(label, job, want):
        a = _shipped(job, p)
        check(f'premise: {label} is shorter than the screen', len(job[3]) < limit, f'{len(job[3])} rows')
        check(f'{label} ships at exactly the screen', a.shape[:2] == (limit, p.width), f'{a.shape[1]}x{a.shape[0]}')
        got = _uniform(a[: limit - len(job[3])])
        check(f'{label} is padded above in {want}', got == want, f'{got}')
        check(f'and {label} ends on its own last row, at the foot of the screen', bool((a[-1] != want).any()))

    def artwork(rows: np.ndarray) -> bool:
        return bool(rows.min() < 235 and rows.max() > 30 and rows.std() > 0)

    with _unplanned():
        after_black = pages(_strip_cbz([1280, 1280], gutter=(0, at(0.60), 150, black)))
    cut_in_black = after_black[0]
    check(
        'premise: a page that opens on artwork and is cut in a black gutter',
        artwork(cut_in_black[3][:10]) and cut_in_black[3][-10:].max() <= 30,
    )
    short_page('a page cut in a black gutter', cut_in_black, ink)
    sliver = after_black[1]
    check(
        'premise: the page after it opens on a sliver of that gutter, then artwork, and no gutter ends it',
        sliver[3][0].max() <= 30 and artwork(sliver[3][4:14]) and artwork(sliver[3][-10:]),
        f'{sliver[3][:6, 0, 0]}',
    )
    topped_page('a page that opens on a sliver of a black gutter and ends in artwork', sliver, paper)

    between = pages(_strip_cbz([1280, 1280, 1280], gutter=[(0, at(1.05), 150), (1, 700, 150, black)]))
    check(
        'premise: the second page opens on a white gutter and is cut in a black one',
        len(between) >= 2 and between[1][3][:10].min() >= 235 and between[1][3][-10:].max() <= 30,
        f'{len(between)} pages',
    )
    short_page('a page between a white gutter and a black one', between[1], ink)

    with _unplanned():
        after = pages(_strip_cbz([1280, 1280], gutter=[(0, 0, 16, black), (0, at(1.05), 150, black)]))
    check(
        'premise: the page after a black gutter past the fold opens on it, and artwork ends it',
        len(after) >= 3 and after[1][3][:10].max() <= 30 and artwork(after[1][3][-10:]) and artwork(after[2][3][:10]),
        f'{len(after)} pages',
    )
    topped_page('a page no gutter ends, after a black one', after[1], ink)

    with _unplanned():
        grey_top = pages(_strip_cbz([1280, 1280], gutter=(0, 0, 150, (60, 60, 60))))[0]
    check(
        'premise: a page that opens on flat grey artwork, and that no gutter ends',
        grey_top[3][:10].std() == 0 and 30 < int(grey_top[3][0, 0, 0]) < 235 and artwork(grey_top[3][-10:]),
        f'{grey_top[3][0, 0]}',
    )
    top = limit - len(grey_top[3])
    shown = _uniform(_shipped(grey_top, p)[top + 8 : top + 200])
    check('premise: it shows that grey as one colour', shown not in (None, ink, paper), f'{shown}')
    topped_page('a page with no gutter at either end, its top flat dark grey', grey_top, shown)


def _same_ground(a, b) -> bool:
    if a is None or b is None:
        return a is b
    return a[1] == b[1] and bool(np.allclose(a[0], b[0], rtol=0, atol=1e-6))


def check_ground_read() -> None:
    luma = np.array([0.299, 0.587, 0.114], np.float32)

    def whole(rows: np.ndarray, limit: int):
        reach = round(limit * webtoon.STRIP_GROUND_REACH)
        minrun = max(1, round(limit * webtoon.STRIP_GUTTER_MIN))
        edge = round(rows.shape[1] * webtoon.STRIP_EDGE)
        part = rows[: 2 * reach, edge : rows.shape[1] - edge].astype(np.float32)
        colour, spread = part.mean(axis=1).astype(np.float64), (part @ luma).std(axis=1).astype(np.float64)
        held = np.concatenate([[spread[0]] * 2, spread, [spread[-1]] * 2])
        flat = np.array([held[i : i + 5].mean() for i in range(len(spread))]) <= webtoon.STRIP_GROUND_FLAT
        s = 0
        while s < len(flat):
            if not flat[s]:
                s += 1
                continue
            e = s
            while e < len(flat) and flat[e]:
                e += 1
            if s > reach:
                return None
            if e - s >= minrun:
                c = colour[s:e]
                off = np.flatnonzero(np.abs(c - c[:5].mean(axis=0)).max(axis=1) > webtoon.STRIP_GROUND_MATCH)
                c = c[: off[0] if len(off) else len(c)]
                return (tuple(float(v) for v in c.mean(axis=0)), len(c)) if len(c) else None
            s = e
        return None

    rng = np.random.default_rng(29)
    w = 160

    def busy(h: int) -> np.ndarray:
        return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)

    def plain(h: int, colour, grain: int = 2) -> np.ndarray:
        return np.clip(np.array(colour, np.int16) + rng.integers(-grain, grain + 1, (h, w, 3)), 0, 255).astype(np.uint8)

    def fade(h: int, a: int, b: int) -> np.ndarray:
        return np.repeat(np.linspace(a, b, h).round().astype(np.uint8)[:, None, None], w, axis=1).repeat(3, axis=2)

    cases = []
    for limit in (1696, 300):
        reach = round(limit * webtoon.STRIP_GROUND_REACH)
        minrun = max(1, round(limit * webtoon.STRIP_GUTTER_MIN))
        for start in (0, 1, 61, 62, 63, 64, 65, 126, 127, 128, reach - 1, reach, reach + 1):
            for length in (minrun - 1, minrun, 4, 60, 63, 64, 66, 2 * reach):
                if length > 0:
                    cases.append((limit, np.concatenate([busy(start), plain(length, (90, 140, 70)), busy(2 * reach)])))
        cases.append((limit, np.concatenate([busy(10), fade(2 * reach, 40, 220)])))
        cases.append((limit, np.concatenate([plain(minrun - 1, (200, 200, 200)), busy(5), plain(80, (30, 60, 90))])))
        cases.append((limit, busy(2 * reach)))
        cases.append((limit, plain(2 * reach, (250, 250, 250), 6)))
        for at in (a for a in (61, 62, 63, 64, 125, 126, 127, 128) if a < 2 * reach):
            spiked = plain(2 * reach, (120, 120, 120), 1)
            spiked[at] = plain(1, (120, 120, 120), 80)[0]
            cases.append((limit, spiked))
    steps = np.concatenate([busy(56), np.zeros((2 + 4 + 200, w, 3), np.uint8)])
    for row, level in zip(range(56, 62), (30, 30, 30, 30, 30, 13), strict=True):
        steps[row] = level
    cases.append((420, steps))
    for _ in range(300):
        limit = int(rng.choice([1696, 300]))
        parts, h = [], 0
        while h < 2 * round(limit * webtoon.STRIP_GROUND_REACH) + 10:
            n = int(rng.integers(1, 140))
            kind = rng.integers(0, 3)
            parts.append(busy(n) if kind == 0 else plain(n, rng.integers(0, 256, 3), int(rng.integers(0, 9))))
            h += n
        cases.append((limit, np.concatenate(parts)))
    wrong = [(i, webtoon._ground(rows, limit), whole(rows, limit)) for i, (limit, rows) in enumerate(cases)]
    wrong = [x for x in wrong if not _same_ground(x[1], x[2])]
    found = sum(1 for limit, rows in cases if whole(rows, limit) is not None)
    check(
        'premise: the cases find a ground on some and none on others',
        0 < found < len(cases),
        f'{found} of {len(cases)}',
    )
    check(
        'the ground read a few rows at a time finds what a read of the whole window finds',
        not wrong,
        f'{len(wrong)} of {len(cases)} differ, first {wrong[:1]}',
    )


def check_ground_pad() -> None:
    p = _strip_profile()
    limit, width = p.height, p.width
    rng = np.random.default_rng(23)
    grey, ink, paper = (80, 86, 104), (0, 0, 0), (255, 255, 255)
    Ground = webtoon._Ground

    def art(h: int, w: int) -> np.ndarray:
        yy, xx = np.mgrid[0:h, 0:w]
        a = np.full((h, w, 3), (240, 220, 90), np.uint8)
        a[(yy // 6 + xx // 6) % 2 == 0] = (40, 30, 120)
        return a

    def flat(h: int, w: int, colour=grey, grain: int = 3) -> np.ndarray:
        noise = rng.integers(-grain, grain + 1, (h, w, 3))
        return np.clip(np.array(colour, np.int16) + noise, 0, 255).astype(np.uint8)

    def shipped(page: np.ndarray, ground=None, edges=(None, None), anchor: str = 'top', prof=p) -> np.ndarray:
        job = ('tile', 1, 'x.png', page, edges, anchor)
        return _shipped(job if ground is None else (*job, ground), prof)

    def mean(a: np.ndarray) -> tuple:
        return tuple(int(v) for v in np.rint(a.reshape(-1, 3).mean(axis=0)))

    def near(a, b, by: int = 3) -> bool:
        return bool(np.abs(np.subtract(a, b, dtype=float)).max() <= by)

    def even(pad: np.ndarray) -> bool:
        return _uniform(pad) is not None

    banded = np.concatenate([art(900, width), flat(400, width)])
    today = shipped(banded)
    check('premise: a page that ends in a flat grey band pads below in black', _uniform(today[1300:]) == ink)
    got = shipped(banded, Ground(bottom=True))
    shown, pad = mean(got[1000:1290]), got[1300:]
    check(
        'a page cut in a grey band is padded below in that grey, as the page shows it',
        near(mean(pad), shown) and even(pad),
        f'pad {mean(pad)}, page {shown}',
    )
    check('and it still ships at exactly the screen', got.shape[:2] == (limit, width), f'{got.shape}')
    check(
        'premise: the colour pass moves that grey, so the pad must take it as shown, not as read',
        not near(shown, grey, 4),
        f'{shown} from {grey}',
    )
    check(
        'a page that only opened on a ground it does not hold keeps its level',
        _uniform(shipped(banded, Ground(top=True))[1300:]) == ink,
    )
    got = shipped(banded, Ground(top=True, above=flat(300, width)))
    check(
        'but takes the ground from the rows above its cut, where the page before ended in it',
        near(mean(got[1300:]), shown),
        f'{mean(got[1300:])}',
    )
    got = shipped(banded, Ground(bottom=True), prof=dataclasses.replace(p, auto_mono=True))
    check('a profile that may render the page mono keeps its level', _uniform(got[1300:]) == ink)

    tall = art(limit + 1, width)
    tall[:, :200] = tall[:, -200:] = flat(limit + 1, 200)
    check(
        'premise: a page a row over the screen at the panel width shrinks one column short',
        round(width * limit / (limit + 1)) == width - 1,
    )
    try:
        got, failure = shipped(tall, Ground(colour=grey)), ''
    except Exception as exc:
        got, failure = None, f'{type(exc).__name__}: {exc}'
    check(
        'padded on its right alone in a ground, it ships at the screen, the pad that ground as the page shows it',
        got is not None
        and got.shape[:2] == (limit, width)
        and even(got[:, -1:])
        and near(mean(got[:, -1:]), mean(got[:, -150:-40])),
        failure or f'{got.shape}, pad {mean(got[:, -1:])}, side {mean(got[:, -150:-40])}',
    )

    edged = art(2 * limit, width)
    edged[:, 6:60] = edged[:, -60:-6] = 255
    edged[::2, :6] = edged[::2, -6:] = 0
    edged[1::2, :6] = edged[1::2, -6:] = 60
    check('premise: with no ground, the page pads black, as its edge reads once shrunk', _sides(shipped(edged)) == ink)
    got = shipped(edged, Ground(colour=(250.0, 250.0, 250.0)))
    check(
        'a white ground along its sides pads them white, weighed against the black it would ship',
        _sides(got) == paper,
        f'{_sides(got)}',
    )

    w = 1000
    upper = art(800, w)
    upper[:, :120] = upper[:, -120:] = 255
    sided = np.concatenate([upper, flat(500, w)])
    got = shipped(sided, Ground(bottom=True), edges=(255.0, None))
    check(
        'a page whose sides are mostly white keeps white pads, though it ends in a grey band',
        _sides(got) == paper and _uniform(got[1305:]) == paper,
        f'sides {_sides(got)}, below {_uniform(got[1305:])}',
    )
    lower = art(1240, w)
    lower[:, :120] = lower[:, -120:] = flat(1240, 120)
    ended = np.concatenate([lower, np.full((60, w, 3), 255, np.uint8)])
    got = shipped(ended, Ground(colour=grey), edges=(None, 255.0))
    check(
        'a page with grey sides that ends on a white gutter keeps white pads',
        _sides(got) == paper and _uniform(got[1305:]) == paper,
        f'sides {_sides(got)}, below {_uniform(got[1305:])}',
    )
    both = np.concatenate([lower, flat(60, w)])
    got = shipped(both, Ground(colour=grey), edges=(None, 255.0))
    check(
        'premise: with grey below it too, the same page takes the grey all round',
        _sides(got) != paper and near(mean(got[1305:]), mean(got[600:1200, 140:250])) and even(got[1305:]),
        f'sides {_sides(got)}, below {mean(got[1305:])}',
    )

    patchy = art(1300, width)
    patchy[900:, : width // 4] = flat(400, width // 4)
    got = shipped(patchy, Ground(colour=grey))
    check('a ground along a quarter of the border leaves the pad as it was', _uniform(got[1300:]) == paper)
    patchy[900:, : width // 2] = flat(400, width // 2)
    got = shipped(patchy, Ground(colour=grey))
    check(
        'and one along half of it, all the rest busy, takes the pad',
        _uniform(got[1300:]) not in (None, paper) and near(_uniform(got[1300:]), mean(got[1000:1290, :400])),
        f'{_uniform(got[1300:])}',
    )
    dark = np.concatenate([art(900, width), np.full((400, width, 3), 6, np.uint8)])
    got = shipped(dark, Ground(colour=(16.0, 16.0, 16.0)))
    check('a ground that would pad near-black where the pad is black leaves it pure black', _uniform(got[1300:]) == ink)
    pale = np.concatenate([art(900, width), flat(400, width, (255, 244, 250), 1)])
    got = shipped(pale, Ground(bottom=True), edges=(0.0, None))
    check(
        'premise: a near-white band of a tint ships short of pure white',
        not near(mean(got[1000:1290]), paper, 0),
        f'{mean(got[1000:1290])}',
    )
    check(
        'a near-white ground of a tint, where the pad is black, pads in pure white',
        _uniform(got[1300:]) == paper,
        f'{_uniform(got[1300:])} under {mean(got[1000:1290])}',
    )

    noisy = np.concatenate(
        [rng.integers(0, 256, (900, width, 3), dtype=np.uint8), flat(400, width, (150, 125, 175), 10)]
    )
    got = shipped(noisy, Ground(bottom=True))
    check(
        'a pad beside busy art is still one colour, the band it was cut in',
        _uniform(got[1300:]) is not None and near(_uniform(got[1300:]), mean(got[1000:1290])),
        f'{_uniform(got[1300:])}, {len(np.unique(got[1300:].reshape(-1, 3), axis=0))} colours',
    )

    for rows, label, switches in ((80, 'long', True), (30, 'short', False)):
        page = np.concatenate([flat(rows, width), art(1300 - rows, width)])
        got = shipped(page, Ground(plain=True), anchor='bottom')
        pad, shown = got[: limit - 1300], mean(got[limit - 1300 + 8 : limit - 1300 + rows - 8])
        check(
            f'a plain page that opens on a {label} grey run is padded above in '
            + ('that grey' if switches else 'black'),
            near(mean(pad), shown) and even(pad) if switches else _uniform(pad) == ink,
            f'pad {mean(pad)}, run {shown}',
        )
    page = np.concatenate([art(1270, width), flat(30, width)])
    got = shipped(page, Ground(plain=True))
    check('and one that ends on a short grey run is padded below in black', _uniform(got[1300:]) == ink)

    def strip(*parts: np.ndarray) -> bytes:
        rows = np.concatenate(parts)
        return _archive_of(*(rows[i : i + 1000] for i in range(0, len(rows), 1000)))

    quiet, second = (90, 90, 90), (150, 150, 150)
    band, other = np.full((120, 800, 3), quiet, np.uint8), np.full((120, 800, 3), second, np.uint8)
    pages = list(_tiles(strip(art(700, 800), band, art(2400, 800), other, art(600, 800)), p))
    first, pieces, last = pages[0], [t for t in pages if t[6].colour is not None], pages[-1]
    check(
        'the page cut in a gutter before the fold may take it, and opens on none',
        first[6].bottom and not first[6].top and near(mean(first[3][-10:]), quiet, 1),
        f'{first[6]}',
    )
    check(
        'every piece of the artwork after it takes that gutter, read from the page before',
        len(pieces) >= 2 and all(near(t[6].colour, quiet, 1) for t in pieces) and pieces[0][1] == 2,
        f'{[(t[1], t[6].colour) for t in pieces]}',
    )
    check(
        'and nothing of its own: no piece may take a run at its own ends, which its neighbours would not',
        len(pieces) >= 2 and all(t[6] == Ground(colour=t[6].colour) for t in pieces),
        f'{[t[6] for t in pieces]}',
    )
    check(
        'the page after the second gutter, cut where it starts, opens on it and holds it',
        last[6].top and near(mean(last[3][:20]), second, 1),
        f'{last[6]}',
    )
    after = list(_tiles(strip(art(700, 800), band, art(600, 800)), p))
    check(
        'the page after a gutter cut before the fold opens on it, and is handed the rows above its cut',
        len(after) == 2
        and after[1][6].top
        and after[1][6].above is not None
        and near(mean(after[1][6].above[-20:]), quiet, 1)
        and not near(mean(after[1][3][:20]), quiet, 1),
        f'{[(len(t[3]), t[6]) for t in after]}',
    )
    past = list(_tiles(strip(art(1300, 800), band, art(900, 800)), p))
    check(
        'a page cut where a gutter starts past the fold may not take it, and the page after opens on it',
        len(past) == 2 and not past[0][6].bottom and past[1][6].top and len(past[0][3]) > limit,
        f'{[(len(t[3]), t[6]) for t in past]}',
    )
    on_fold = list(_tiles(strip(art(limit - 1, width), np.full((120, width, 3), quiet, np.uint8), art(600, width)), p))
    check(
        'premise: a gutter that starts on the last row before the fold is cut at that row',
        len(on_fold) == 2 and len(on_fold[0][3]) == limit - 1 and on_fold[1][6].top,
        f'{[(len(t[3]), t[6]) for t in on_fold]}',
    )
    check(
        'and the page before it, holding none of it, may not take it, nor hand its art on as the gutter',
        len(on_fold) == 2 and not on_fold[0][6].bottom and on_fold[1][6].above is None,
        f'{[(len(t[3]), t[6], None if t[6].above is None else len(t[6].above)) for t in on_fold]}',
    )
    shown = _shipped(first, p)
    check(
        'and the page cut in it is padded below in it',
        near(mean(shown[len(first[3]) :]), mean(shown[len(first[3]) - 60 : len(first[3]) - 5])),
        f'{mean(shown[len(first[3]) :])}',
    )
    with _unplanned():
        cut = list(_tiles(strip(art(700, 800), band, art(2400, 800), band, art(600, 800)), p))
    through = [t for t in cut if t[5] == 'bottom']
    check(
        'a page cut through artwork takes no ground from its cut, nor does the page after it',
        len(through) >= 1 and not any(t[6].bottom for t in through) and not cut[cut.index(through[0]) + 1][6].top,
        f'{[(t[1], t[5], t[6]) for t in cut]}',
    )


def check_strip_paper() -> None:
    p = _strip_profile()
    limit, width = p.height, p.width
    margin = round(limit * webtoon.STRIP_TOP_MARGIN)
    rng = np.random.default_rng(206)
    ground = np.array((77, 81, 93), np.int16)

    def art(n: int) -> np.ndarray:
        return rng.integers(0, 256, (n, width, 3), dtype=np.uint8)

    def paper(n: int, specks: int = 2, lines: bool = False, soft: bool = False) -> np.ndarray:
        rows = ground + rng.integers(-3 if soft else -12, 4 if soft else 13, (n, width, 1))
        if soft:
            rows = rows + np.linspace(-20, 20, width).astype(np.int16)[None, :, None]
        for _ in range(0 if soft else specks):
            rows[np.arange(n), rng.integers(20, width - 20, n)] = ground + 40
        if lines:
            rows[:, 400:406] = rows[:, 900:906] = 20
        return np.clip(rows, 0, 255).astype(np.uint8)

    def luma(rows: np.ndarray) -> np.ndarray:
        edge = round(width * webtoon.STRIP_EDGE)
        return rows[:, edge : width - edge].astype(np.float64) @ np.array([0.299, 0.587, 0.114])

    def cut(*parts: np.ndarray):
        rows = np.concatenate(parts)
        pages = list(_tiles(_archive_of(*(rows[i : i + 1000] for i in range(0, len(rows), 1000))), p))
        index = {r.tobytes(): i for i, r in enumerate(rows)}
        return [(index.get(t[3][0].tobytes()), t) for t in pages]

    grain, lined, soft = paper(200), paper(200, lines=True), paper(200, soft=True)
    spread = _spread(grain)
    off = (np.abs(luma(grain) - luma(grain).mean(axis=1, keepdims=True)) > 24).sum(axis=1)
    check(
        'premise: paper spreads past a flat band, and holds two specks or fewer off its mean a row',
        bool((spread > webtoon.STRIP_FAINT).all()) and off.max() <= 2 and luma(grain).std(axis=1).max() <= 10,
        f'spread {spread.min()}..{spread.max()}, off {off.max()}, std {luma(grain).std(axis=1).max():.1f}',
    )
    lohi = webtoon._lohi(grain)
    check('rows of grain and specks are paper', bool(webtoon._paper_rows(grain, lohi).all()))
    check(
        'premise: a soft gradient is nowhere as far off its mean as a speck, but spreads past paper',
        bool((np.abs(luma(soft) - luma(soft).mean(axis=1, keepdims=True)) < 24).all())
        and luma(soft).std(axis=1).min() > 10
        and bool((_spread(soft) > webtoon.STRIP_FAINT).all()),
        f'std {luma(soft).std(axis=1).min():.1f}',
    )
    check('a soft gradient is not paper', not webtoon._paper_rows(soft, webtoon._lohi(soft)).any())
    check('nor is paper with a bubble across it', not webtoon._paper_rows(lined, webtoon._lohi(lined)).any())
    faint = _faint_lined(np.full((20, width, 3), ground, np.int16))
    check(
        'premise: a flat row with a faint line across it spreads past a gutter, within a flat band',
        bool((webtoon.STRIP_QUIET < _spread(faint)).all() and (_spread(faint) <= webtoon.STRIP_FAINT).all()),
    )
    check('nor is a flat row with a faint line across it', not webtoon._paper_rows(faint, webtoon._lohi(faint)).any())
    count = np.full((2, width, 3), ground, np.uint8)
    count[0, 100:103] = count[1, 100:104] = ground + 40
    allowance = webtoon.STRIP_PAPER_SPECKS * (width - 2 * round(width * webtoon.STRIP_EDGE))
    check('premise: three pixels off a row are within the allowance at this width, four not', 3 <= allowance < 4)
    check(
        'a row is paper with three pixels off its mean, and not with four',
        webtoon._paper_rows(count, webtoon._lohi(count)).tolist() == [True, False],
        f'{webtoon._paper_rows(count, webtoon._lohi(count)).tolist()}',
    )

    a, b = round(0.8 * limit), round(1.1 * limit)
    pages = cut(art(a), paper(b - a), art(round(0.6 * limit)))
    check(
        'a page with paper across its fold, and no gutter, is cut at the fold',
        pages[0][0] == 0 and len(pages[0][1][3]) == limit,
        f'{[(at, len(t[3])) for at, t in pages]}',
    )
    check(
        'and the page after skips the paper bar the margin',
        len(pages) > 1 and pages[1][0] == b - margin,
        f'opens at {pages[1][0] if len(pages) > 1 else None}, paper ends {b}, margin {margin}',
    )
    check(
        'the first ends in the paper, and the second opens on it',
        len(pages) > 1 and pages[0][1][6].bottom and pages[1][1][6].top,
        f'{[t[6] for _, t in pages[:2]]}',
    )

    a, b = round(1.2 * limit), round(1.5 * limit)
    pages = cut(art(a), paper(b - a), art(limit))
    check(
        'with paper only past the fold, the page is cut where it starts',
        pages[0][0] == 0 and len(pages[0][1][3]) == a and len(pages) > 1 and pages[1][0] == b - margin,
        f'{[(at, len(t[3])) for at, t in pages]}, paper {a}..{b}',
    )
    a, b = round(0.4 * limit), round(0.52 * limit)
    pages = cut(art(a), paper(b - a), art(round(1.6 * limit)))
    check(
        'paper that ends just past the gutter floor ends the page, however little of it lies past',
        len(pages[0][1][3]) == b and b - int(limit * webtoon.STRIP_GUTTER_FLOOR) < 40,
        f'{[(at, len(t[3])) for at, t in pages[:2]]}, paper {a}..{b}',
    )
    a = round(1.6 * limit)
    pages = cut(art(a), paper(round(0.3 * limit)), art(limit))
    check(
        'but not when it starts further past the fold than a flat band is looked for',
        len(pages[0][1][3]) < a,
        f'{[(at, len(t[3])) for at, t in pages]}, paper at {a}',
    )

    a, b = round(0.6 * limit), round(0.85 * limit)
    head = np.concatenate([art(round(0.25 * limit)), np.full((round(0.05 * limit), width, 3), 255, np.uint8)])
    pages = cut(head, art(a - len(head)), paper(b - a), art(round(1.3 * limit)))
    first = pages[0][1]
    check(
        'paper that ends before the fold ends the page, and the next opens after it',
        len(first[3]) == b and len(pages) > 1 and pages[1][0] == b,
        f'{[(at, len(t[3])) for at, t in pages]}',
    )
    check('premise: that page has white gutter rows in it, so no run at its end counts but the cut', not first[6].plain)
    shown = _shipped(first, p)
    pad, along = shown[b + 4 :], shown[a + 20 : b - 20]
    check(
        'and it is padded below in the paper, as the page shows it',
        first[6].bottom
        and _uniform(pad) is not None
        and bool(np.abs(np.subtract(_uniform(pad), along.reshape(-1, 3).mean(axis=0))).max() <= 4),
        f'pad {_uniform(pad)}, paper shown {along.reshape(-1, 3).mean(axis=0).round()}',
    )

    for label, kind in (('a soft gradient', {'soft': True}), ('paper with a bubble across it', {'lines': True})):
        rows = np.concatenate([art(round(0.8 * limit)), paper(round(0.3 * limit), **kind), art(round(1.2 * limit))])
        pages = cut(rows)
        kept = np.zeros(len(rows), bool)
        for at, t in pages:
            if at is not None:
                kept[at : at + len(t[3])] = True
        check(
            f'{label} is not cut in as paper, and none of it is skipped',
            all(at is not None for at, _ in pages) and bool(kept.all()),
            f'{int((~kept).sum())} rows skipped, {[(at, len(t[3])) for at, t in pages]}',
        )
    a, short = round(0.8 * limit), 40
    check('premise: 40 rows are less than a band', short < round(limit * webtoon.STRIP_BAND_MIN))
    pages = cut(art(a), paper(short), art(round(1.2 * limit)))
    check(
        'a run of paper shorter than a band does not end a page',
        not pages[0][1][6].bottom and len(pages[0][1][3]) != a + short,
        f'{[(at, len(t[3]), t[6]) for at, t in pages[:2]]}',
    )

    a, b = round(0.6 * limit), round(0.7 * limit)
    light = (255 - rng.integers(0, 20, (b - a, width, 3))).astype(np.uint8)
    pages = cut(art(a), light, art(round(0.2 * limit)), paper(round(0.2 * limit)), art(round(1.2 * limit)))
    check(
        'premise: the light band is no gutter, too noisy, but a loose one',
        bool((_spread(light) > webtoon.STRIP_QUIET).all()) and bool((light.min(axis=(1, 2)) >= 235).all()),
    )
    check(
        'a loose gutter in reach ends the page before paper does',
        len(pages[0][1][3]) == b,
        f'{[(at, len(t[3])) for at, t in pages[:2]]}, loose ends {b}',
    )

    rows = np.concatenate([art(6 * limit), paper(round(0.3 * limit)), art(limit)])
    seen = []
    real = webtoon._paper_rows

    def counted(part, lohi):
        seen.append(len(part))
        return real(part, lohi)

    with mock.patch.object(webtoon, '_paper_rows', counted):
        pages = cut(rows)
    check(
        'each row is read for paper at most once, though cut after cut looks at it',
        sum(seen) <= len(rows) and len(seen) > 2,
        f'{sum(seen)} rows read in {len(seen)} reads, strip {len(rows)}',
    )
    check(
        'and artwork is only sampled: no more than a quarter of the strip is read',
        sum(seen) < len(rows) // 4,
        f'{sum(seen)} rows read, strip {len(rows)}',
    )
    held = webtoon._Held(64)
    held.add(paper(100))
    got = held.paper()[10:60]
    known = held.known[held.start : held.stop].copy()
    check(
        'a row read for paper keeps its answer beside it in the strip, and no other row has one',
        bool(got.all()) and bool((known[10:60] == 1).all()) and bool((np.delete(known, np.s_[10:60]) == -1).all()),
        f'{np.unique(known, return_counts=True)}',
    )
    held.drop(5)
    held.add(art(200))
    known = held.known[held.start : held.stop]
    check('premise: adding past the headroom moved the rows', held.start == 0 and len(known) == 295)
    check(
        'and keeps it when the rows are moved, every other row unread',
        bool((known[5:55] == 1).all()) and bool((np.delete(known, np.s_[5:55]) == -1).all()),
        f'{np.unique(known, return_counts=True)}',
    )

    def every(mask: np.ndarray, first: int, end: int, band: int) -> list[tuple[int, int]]:
        out, s = [], None
        for i in range(first, end + 1):
            on = i < end and bool(mask[i])
            if on and s is None:
                s = i
            elif not on and s is not None:
                if i - s >= band:
                    out.append((s, i))
                s = None
        return out

    def sampled(mask: np.ndarray, first: int, end: int, band: int) -> list[tuple[int, int]]:
        known = webtoon._Paper(np.zeros((len(mask), 1, 3), np.uint8), None, mask.astype(np.int8))
        return webtoon._paper_runs(known, first, end, band)

    trials, wrong = 0, []
    for seed in range(400):
        r = np.random.default_rng(seed)
        band = int(r.integers(2, 60))
        lengths = r.integers(1, 3 * band, 200)
        mask = np.repeat(np.arange(len(lengths)) % 2 == seed % 2, lengths)
        first = int(r.integers(0, 3 * band))
        end = int(r.integers(first, len(mask) + 1))
        trials += 1
        if sampled(mask, first, end, band) != every(mask, first, end, band):
            wrong.append(seed)
    for band, mask in ((4, '0111101111'), (4, '1111'), (4, '0011110'), (3, '110110111'), (5, '1111011111')):
        mask = np.array([c == '1' for c in mask])
        trials += 1
        if sampled(mask, 0, len(mask), band) != every(mask, 0, len(mask), band):
            wrong.append((band, mask.astype(int).tolist(), sampled(mask, 0, len(mask), band)))
    check(
        'sampling every band-th row finds the same runs of paper as reading them all',
        not wrong,
        f'{len(wrong)} of {trials} differ: {wrong[:3]}',
    )


def check_strip_width() -> None:
    strips = {n: p for n, p in profiles.PROFILES.items() if p.reslice}
    check('the table carries webtoon profiles', bool(strips), 'none sets reslice = true')
    prof = _strip_profile()
    check(
        'every webtoon profile leaves the strip alone',
        all(not p.autocrop and not p.rotate_wide for p in strips.values()),
        f'{[(n, p.autocrop, p.rotate_wide) for n, p in strips.items() if p.autocrop or p.rotate_wide]}',
    )

    def strip(w: int, h: int) -> pyvips.Image:
        a = np.full((h, w), 255, np.uint8)
        a[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 40
        return pyvips.Image.new_from_memory(a.tobytes(), w, h, 1, 'uchar')

    tall = (400, 1000, 1280, 2400)
    seen = [pipeline.fit_to_width(strip(800, sh), prof.width, prof) for sh in tall]
    widths = {im.width for im in seen}
    check('the strip reader puts every slice on exactly the panel width', widths == {prof.width}, f'{sorted(widths)}')
    for im, src_h in zip(seen, tall, strict=True):
        want = round(src_h * prof.width / 800)
        check(
            f'a {src_h} px slice keeps its aspect ({want} px tall)',
            abs(im.height - want) <= 1,
            f'got {im.height}, wanted {want}',
        )

    narrow = dataclasses.replace(prof, upscale_max=1.1)
    im = pipeline.fit_to_width(strip(400, 900), narrow.width, narrow)
    want = round(900 * narrow.width / 400)
    check(
        'upscale_max does not cap the strip reader',
        im.width == narrow.width and abs(im.height - want) <= 1,
        f'{im.width}x{im.height}, wanted {narrow.width}x{want} ({narrow.width / 400:.2f}x, cap {narrow.upscale_max})',
    )


def check_pad_seam() -> None:
    prof = profiles.PROFILES['kindle-colorsoft-1-2']
    tw = prof.width
    th = round(tw * prof.aspect)

    for tone in (0, 60, 127, 128, 200, 247, 255):
        sw, sh = 700, 1000
        a = np.full((sh, sw), tone, np.uint8)
        blob = pyvips.Image.new_from_memory(a.tobytes(), sw, sh, 1, 'uchar').pngsave_buffer()

        geom = pipeline._geometry(blob, prof, tw, th, mono=True)
        cx, cy, cw, ch = geom.content
        check(f'premise: a page of tone {tone} is padded', (cw, ch) != (tw, th), f'content {cw}x{ch}')
        if (cw, ch) == (tw, th):
            continue
        out, _mime = pipeline.render_page(blob, prof)
        im = pyvips.Image.new_from_buffer(out, '')
        arr = np.ndarray(buffer=im.write_to_memory(), dtype=np.uint8, shape=(im.height, im.width))
        mask = np.ones(arr.shape, bool)
        mask[cy : cy + ch, cx : cx + cw] = False
        pad = np.unique(arr[mask])
        want = 0 if tone < 128 else 255
        check(
            f'pad took the nearer end of the ladder (source tone {tone})',
            len(pad) == 1 and int(pad[0]) == want,
            f'pad={[int(v) for v in pad]}, wanted {want}',
        )

    def level(draw, horizontal=True, vertical=True, below=None) -> float:
        a = np.full((1000, 700), 250, np.uint8)
        draw(a)
        im = pyvips.Image.new_from_memory(a.tobytes(), 700, 1000, 1, 'uchar')
        return pipeline._mono_pad_level(im, horizontal, vertical, vertical if below is None else below)

    def dark_all(a):
        a[:] = 10
        a[400:600, 300:400] = 250

    def dark_left(a):
        a[:, :60] = 10

    def dark_lr(a):
        a[:, :60] = 10
        a[:, -60:] = 10

    def dark_tb(a):
        a[:60, :] = 10
        a[-60:, :] = 10

    def dark_top(a):
        a[:60, :] = 10

    check('a white page is padded white', level(lambda _a: None) == 255.0)
    check('a dark page is padded black', level(dark_all) == 0.0, f'{level(dark_all)}')
    check(
        'padded edges that disagree fall back to white',
        level(dark_left) == 255.0,
        f'{level(dark_left)}',
    )
    check(
        'both padded sides dark is still black',
        level(dark_lr, horizontal=True, vertical=False) == 0.0,
        f'{level(dark_lr, True, False)}',
    )
    check(
        'a page dark on one side and white on the other pads white',
        level(dark_left, horizontal=True, vertical=False) == 255.0,
        f'{level(dark_left, True, False)}',
    )
    check(
        'an unpadded edge gets no vote: padded above alone, a dark top pads black over a white bottom and sides',
        level(dark_top, horizontal=False, vertical=True, below=False) == 0.0,
        f'{level(dark_top, False, True, False)}',
    )
    check(
        'and it does vote when that side IS padded',
        level(dark_tb, horizontal=False, vertical=True) == 0.0,
        f'{level(dark_tb, False, True)}',
    )

    def flat_dark_left_mixed_right(a):
        a[:, :2] = 10
        a[:400, -2:] = 0
        a[400:, -2:] = 250

    def both_edges_graded(a):
        ramp = np.linspace(0, 120, 1000).astype(np.uint8)[:, None]
        a[:, :2] = ramp
        a[:, -2:] = ramp

    check(
        'a mixed edge abstains rather than forcing a tie-break',
        level(flat_dark_left_mixed_right, horizontal=True, vertical=False) == 0.0,
        f'{level(flat_dark_left_mixed_right, True, False)}',
    )
    check(
        'when no consulted edge is flat, the pad is white',
        level(both_edges_graded, horizontal=True, vertical=False) == 255.0,
        f'{level(both_edges_graded, True, False)}',
    )

    def noisy_dark_edges(a):
        noise = np.where(np.arange(1000) % 2 == 0, 8, 14).astype(np.uint8)[:, None]
        a[:, :2] = noise
        a[:, -2:] = noise

    check(
        'an edge with ordinary scan noise still votes',
        level(noisy_dark_edges, horizontal=True, vertical=False) == 0.0,
        f'{level(noisy_dark_edges, True, False)}',
    )

    a = np.full((1000, 700), 255, np.uint8)
    a[:12, :] = 0
    a[-12:, :] = 0
    haloing = pyvips.Image.new_from_memory(a.tobytes(), 700, 1000, 1, 'uchar').pngsave_buffer()
    geom = pipeline._geometry(haloing, prof, tw, th, mono=True)
    cx, cy, cw, ch = geom.content
    out, _mime = pipeline.render_page(haloing, prof)
    im = pyvips.Image.new_from_buffer(out, '')
    arr = np.ndarray(buffer=im.write_to_memory(), dtype=np.uint8, shape=(im.height, im.width))
    mask = np.ones(arr.shape, bool)
    mask[cy : cy + ch, cx : cx + cw] = False
    vals = np.unique(arr[mask])
    check(
        'an unsharp halo does not survive in the margin',
        len(vals) == 1 and int(vals[0]) == 255,
        f'{len(vals)} distinct pad values: {[int(v) for v in vals[:4]]}',
    )

    seen = []
    real_flatten = pipeline._flatten_pad

    def spy(a_, content, level):
        seen.append((float(level), int(a_.max())))
        return real_flatten(a_, content, level)

    pipeline._flatten_pad = spy
    try:
        pipeline.render_page(haloing, prof)
    finally:
        pipeline._flatten_pad = real_flatten
    check(
        'the png4 flatten is given a ladder index, not a 0-255 level',
        len(seen) == 1 and seen[0][0] <= 15.0 and seen[0][1] <= 15,
        f'level={seen[0][0] if seen else None}, array max={seen[0][1] if seen else None}',
    )

    rgb = np.zeros((900, 600, 3), np.uint8)
    rgb[:, :, 0], rgb[:, :, 1] = 240, 40
    cblob = pyvips.Image.new_from_memory(rgb.tobytes(), 600, 900, 3, 'uchar').pngsave_buffer()
    cgeom = pipeline._geometry(cblob, prof, tw, th, mono=False)
    check('the colour path is not given a snapped pad', cgeom.pad is None, f'{cgeom.pad!r}')


def check_edge_line() -> None:
    prof = profiles.PROFILES['kobo-clara-hd-2e-bw']
    thr = prof.autocrop_threshold
    w, h = 800, 1200

    def page(draw):
        a = np.full((h, w), 255, np.uint8)
        a[60 : h - 60, 50 : w - 50] = 90
        draw(a)
        return pyvips.Image.new_from_memory(a.tobytes(), w, h, 1, 'uchar')

    clean = page(lambda _a: None)
    check(
        'a clean page is not shaved',
        pipeline._strip_edge_lines(clean, thr) == (0, 0, 0, 0),
        str(pipeline._strip_edge_lines(clean, thr)),
    )

    def one_line(a):
        a[:, w - 1] = 0

    lined = page(one_line)
    check(
        'a 1px line welded to the right edge is shaved',
        pipeline._strip_edge_lines(lined, thr) == (0, 0, 1, 0),
        str(pipeline._strip_edge_lines(lined, thr)),
    )

    check('premise: the lines below are no thicker than the cap', pipeline._LINE_MAX >= 4, f'{pipeline._LINE_MAX}')
    for thick in (2, 3, 4):

        def thick_line(a, t=thick):
            a[:, w - t :] = 0

        got = pipeline._strip_edge_lines(page(thick_line), thr)
        check(f'a {thick}px line welded to the right edge is shaved whole', got == (0, 0, thick, 0), str(got))

    def frame(a):
        a[:, :3] = 0
        a[:, w - 3 :] = 0
        a[:3, :] = 0
        a[h - 3 :, :] = 0

    got = pipeline._strip_edge_lines(page(frame), thr)
    check('3px lines on all four edges are all shaved whole', got == (3, 3, 3, 3), str(got))
    clean_crop = pipeline._autocrop_box(clean, prof)
    for thick in (1, 2, 3, 4):

        def right_line(a, t=thick):
            a[:, w - t :] = 0

        got = pipeline._autocrop_box(page(right_line), prof)
        check(
            f'autocrop finds exactly the unlined box past a {thick}px edge line',
            got == clean_crop,
            f'{got} vs {clean_crop}',
        )

    def draw_all(a):
        a[:, 0] = 0
        a[:, w - 1] = 0
        a[0, :] = 0
        a[h - 1, :] = 0

    check(
        'lines on all four edges are all shaved',
        pipeline._strip_edge_lines(page(draw_all), thr) == (1, 1, 1, 1),
        str(pipeline._strip_edge_lines(page(draw_all), thr)),
    )

    def dashed(a):
        a[::4, w - 1] = 0

    check(
        'a sparse mark along the edge is NOT shaved',
        pipeline._strip_edge_lines(page(dashed), thr)[2] == 0,
        str(pipeline._strip_edge_lines(page(dashed), thr)),
    )

    def five(a):
        a[:, w - 5 :] = 0

    shaved = pipeline._strip_edge_lines(page(five), thr)
    check('a line thicker than the cap is left alone', shaved[2] == 0, f'shaved {shaved[2]}')

    def grey_line(level):
        def draw(a):
            a[:, w - 1] = level

        return draw

    at = pipeline._strip_edge_lines(page(grey_line(255 - thr)), thr)
    past = pipeline._strip_edge_lines(page(grey_line(254 - thr)), thr)
    check(
        'an edge line is ink only once it is more than the threshold from paper',
        at == (0, 0, 0, 0) and past == (0, 0, 1, 0),
        f'at {255 - thr}: {at}, one level darker: {past}',
    )


def check_dark_margin_crop() -> None:
    prof = profiles.PROFILES['kobo-clara-hd-2e-bw']
    w, h, inset = 900, 1300, 90

    def bordered(ink_border: bool, paper_left: bool = False) -> pyvips.Image:
        bg, fg = (0, 255) if ink_border else (255, 40)
        a = np.full((h, w), bg, np.uint8)
        a[inset : h - inset, inset : w - inset] = fg
        if paper_left:
            a[:, :inset] = 255
        return pyvips.Image.new_from_memory(a.tobytes(), w, h, 1, 'uchar')

    ink, paper, mixed = bordered(True), bordered(False), bordered(True, paper_left=True)
    check('every edge of an ink-bordered page reads as ink', all(pipeline._dark_edges(ink)))
    check('no edge of a paper-bordered page does', not any(pipeline._dark_edges(paper)))
    check(
        'and the decision is per edge, not per page',
        pipeline._dark_edges(mixed) == (False, True, True, True),
        f'{pipeline._dark_edges(mixed)}',
    )

    box = pipeline._autocrop_box(ink, prof)
    check('an ink border is cropped away', box is not None, 'box refused')
    if box:
        left, top, bw, bh = box
        check(
            'and the crop lands on the content, not the border',
            abs(left - inset) <= 4
            and abs(top - inset) <= 4
            and abs(bw - (w - 2 * inset)) <= 8
            and abs(bh - (h - 2 * inset)) <= 8,
            f'box={box}, wanted about ({inset}, {inset}, {w - 2 * inset}, {h - 2 * inset})',
        )

    band = np.full((h, w), 255, np.uint8)
    band[:, :120] = 0
    band[200 : h - 200, 300 : w - 200] = 40
    one_side = pyvips.Image.new_from_memory(band.tobytes(), w, h, 1, 'uchar')
    check(
        'a band down one side reads as ink on that edge only',
        pipeline._dark_edges(one_side) == (True, False, False, False),
        f'{pipeline._dark_edges(one_side)}',
    )
    ob = pipeline._autocrop_box(one_side, prof)
    check('and that band is trimmed away', ob is not None and ob[0] >= 110, f'box={ob}')

    solid = pyvips.Image.new_from_memory(np.full((h, w), 0, np.uint8).tobytes(), w, h, 1, 'uchar')
    check('a page that is solid ink is refused, not cropped away', pipeline._autocrop_box(solid, prof) is None)


def check_mono_one_band() -> None:
    w, h = 2000, 2800
    rng = np.random.default_rng(66)
    grey = np.full((h, w), 255, np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    grey[200 : h - 200, 150 : w - 150] = (((xx // 3 + yy // 3) % 2) * 200)[200 : h - 200, 150 : w - 150]
    rgb = np.repeat(grey[..., None], 3, axis=2).astype(np.int16) + rng.integers(-1, 2, (h, w, 3))
    src = pyvips.Image.new_from_memory(np.clip(rgb, 0, 255).astype(np.uint8).tobytes(), w, h, 3, 'uchar')
    blob = src.jpegsave_buffer(Q=92)

    seen = {'folio': [], 'descreen': []}
    real_strip, real_descreen = folio.strip, pipeline.descreen

    def strip(im, *args, **kwargs):
        seen['folio'].append(im.bands)
        return real_strip(im, *args, **kwargs)

    def descreen(im, *args, **kwargs):
        seen['descreen'].append(im.bands)
        return real_descreen(im, *args, **kwargs)

    folio.strip, pipeline.descreen = strip, descreen
    try:
        for name, source in (
            ('kobo-clara-hd-2e-bw', None),
            ('kindle-colorsoft-1-2', None),
            ('kindle-colorsoft-1-2', pyvips.Image.new_from_buffer(blob, '')),
        ):
            for got in seen.values():
                got.clear()
            prof = profiles.PROFILES[name]
            try:
                pipeline.render_page(blob, prof, source=source)
                err = ''
            except Exception as exc:
                err = repr(exc)
            how = 'handed the page' if source is not None else 'from the bytes'
            check(
                f'a grey page stored as RGB reaches the full-size passes as one band ({name}, {how})',
                not err and seen['folio'] == [1] and seen['descreen'] == [1],
                err or f'bands seen: {seen}',
            )
    finally:
        folio.strip, pipeline.descreen = real_strip, real_descreen
    check(
        'premise: that page is three bands, and grey enough for auto-mono',
        pyvips.Image.new_from_buffer(blob, '').bands == 3
        and pipeline._chroma_of(pyvips.Image.new_from_buffer(blob, ''))
        < profiles.PROFILES['kindle-colorsoft-1-2'].mono_chroma_threshold,
    )


def check_autocrop_open() -> None:
    w, h = 900, 1300
    prof = profiles.PROFILES['kobo-clara-hd-2e-bw']

    def page(mark=None, art_to_edge=False) -> bytes:
        a = np.full((h, w), 255, np.uint8)
        a[80 : h - 80, 60 : w - 60] = 60
        if art_to_edge:
            a[80 : h - 80, 60:] = 60
        if mark == 'thin':
            a[h - 60 : h - 36, w // 2 : w // 2 + 2] = 0
        elif mark == 'dense':
            for x in (w // 2 - 6, w // 2 + 2):
                a[h - 60 : h - 36, x : x + 3] = 0
            a[h - 38 : h - 36, w // 2 + 2 : w // 2 + 12] = 0
        return pyvips.Image.new_from_memory(a.tobytes(), w, h, 1, 'uchar').pngsave_buffer()

    def box(blob):
        return pipeline._autocrop_box(pyvips.Image.new_from_buffer(blob, '').colourspace('b-w'), prof)

    clean = box(page())
    thin = box(page('thin'))
    check(
        'a thin mark no longer anchors the bottom edge',
        clean is not None and thin is not None and abs(thin[3] - clean[3]) <= 6,
        f'clean={clean} thin={thin}',
    )

    raw = pyvips.Image.new_from_buffer(page('thin'), '').colourspace('b-w')
    naive = raw.gaussblur(2).find_trim(threshold=prof.autocrop_threshold, background=255)
    check(
        'the un-opened box really was defeated by it',
        thin is not None and naive[1] + naive[3] > thin[1] + thin[3] + 15,
        f'un-opened bottom={naive[1] + naive[3]} opened bottom={thin[1] + thin[3] if thin else None}',
    )

    dense = box(page('dense'))
    check(
        'a dense glyph survives, as documented',
        dense is not None and clean is not None and dense[3] > clean[3] + 15,
        f'clean={clean} dense={dense}',
    )

    edge = box(page(art_to_edge=True))
    check(
        'artwork reaching an edge still holds it',
        edge is not None and edge[0] + edge[2] >= w - 4,
        f'{edge} on a {w}px page',
    )

    a = np.full((h, w), 255, np.uint8)
    a[80 : h - 80, 60 : w - 60] = 60
    a[h - 70 : h - 30, 60 : w - 60] = 0
    banded = pyvips.Image.new_from_memory(a.tobytes(), w, h, 1, 'uchar').pngsave_buffer()
    bim = pyvips.Image.new_from_buffer(banded, '').colourspace('b-w')
    bb = pipeline._autocrop_box(bim, prof)
    check(
        'a margin band full of ink is kept, not opened away',
        bb is not None and bb[1] + bb[3] >= h - 34,
        f'{bb} on a {h}px page',
    )

    ws = pipeline._open_window(pyvips.Image.black(700, 1000))
    wb = pipeline._open_window(pyvips.Image.black(3000, 4200))
    check(
        'the median window scales with the page and stays odd',
        ws % 2 == 1 and wb % 2 == 1 and 3 <= ws < wb <= 21,
        f'700px->{ws}  3000px->{wb}',
    )

    thr = prof.autocrop_threshold

    def noise(shape: str, far: int, near: int, seed: int) -> pyvips.Image:
        rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[0:120, 0:160]
        if shape == 'blob':
            density = np.clip(1.2 - np.hypot(xx - 80, yy - 60) / 50, 0, 1)
        else:
            density = np.where(np.minimum.reduce([xx, yy, 159 - xx, 119 - yy]) < 30, 0.3, 0.0)
        a = np.where(rng.random((120, 160)) < density, far, near).astype(np.uint8)
        return pyvips.Image.new_from_memory(a.tobytes(), 160, 120, 1, 'uchar')

    def median_trim(im: pyvips.Image, window: int, fill: float, background: int) -> list[int]:
        e = window // 2
        padded = im.embed(e, e, im.width + 2 * e, im.height + 2 * e, extend='background', background=[fill])
        ranked = padded.rank(window, window, (window * window) // 2).crop(e, e, im.width, im.height)
        return list(ranked.find_trim(threshold=thr, background=background))

    differs, moved, tried = [], 0, 0
    levels = [(0, 255), (0, 255 - thr), (255, 0), (255, thr)]
    widest = pipeline._open_window(pyvips.Image.black(20_000, 20_000))
    for shape, windows in (('blob', (3, 7, widest)), ('frame', (7,))):
        for n, (far, near) in enumerate(levels):
            im = noise(shape, far, near, 10 + n)
            for window in windows:
                for fill in (255.0, 0.0):
                    find = pipeline._opened_trim(im, window, fill, thr)
                    for background in (255, 0):
                        want = median_trim(im, window, fill, background)
                        if shape == 'blob':
                            tried += 1
                            moved += want != list(im.find_trim(threshold=thr, background=background))
                        if list(find(background)) != want:
                            differs.append(f'{shape} {far}/{near} window {window} pad {fill:.0f} paper {background}')
    check('premise: the median moves the box on the blobs', moved > 0, f'{moved} of {tried}')
    frame = noise('frame', 0, 255, 10)
    check(
        'premise: on the frame, the pad alone decides whether there is a box',
        median_trim(frame, 7, 255.0, 255) != median_trim(frame, 7, 0.0, 255),
        f'{median_trim(frame, 7, 255.0, 255)} vs {median_trim(frame, 7, 0.0, 255)}',
    )
    check(
        'the opened trim finds the box a median filter would, on either paper, pad and threshold boundary, '
        f'up to the widest window it takes ({widest})',
        not differs,
        '; '.join(differs[:4]),
    )


def check_cover_delivery() -> None:
    import io as _io
    import zipfile as _zf

    from inksetter.imaging import cbz as _cbz

    prof = profiles.PROFILES['kobo-clara-hd-2e-bw']
    raw = _cbz_bytes(3)
    page1 = _zf.ZipFile(_io.BytesIO(raw)).read('p000.jpg')

    thumb = pyvips.Image.new_from_buffer(page1, '').thumbnail_image(160).jpegsave_buffer(Q=50)
    check(
        'a downscaled re-encode is the same picture',
        pipeline.same_picture(page1, thumb),
        f'corr={float((pipeline._norm_grid(page1) * pipeline._norm_grid(thumb)).mean()):.3f}',
    )
    block = np.full((2400, 1600), 255, np.uint8)
    block[100:1200, 100:1400] = 0
    unrelated = pyvips.Image.new_from_memory(block.tobytes(), 1600, 2400, 1, 'uchar').jpegsave_buffer(Q=92)
    check(
        'a different picture is not the same picture',
        not pipeline.same_picture(page1, unrelated),
        f'corr={float((pipeline._norm_grid(page1) * pipeline._norm_grid(unrelated)).mean()):.3f}',
    )
    check(
        'unreadable bytes are not the same picture as anything',
        not pipeline.same_picture(page1, b'<html>no</html>'),
    )

    def pages(blob):
        z = _zf.ZipFile(_io.BytesIO(blob))
        return [n for n in z.namelist() if _cbz.is_image(n)], z

    base, _ = pages(b''.join(_cbz.repack_iter(_io.BytesIO(raw), prof)))

    small_art = np.full((450, 300), 255, np.uint8)
    small_art[40:410, 30:270] = (np.indices((370, 240)).sum(axis=0) // 6 % 2 * 200 + 30).astype(np.uint8)
    art = pyvips.Image.new_from_memory(small_art.tobytes(), 300, 450, 1, 'uchar').pngsave_buffer()
    as_cover = pipeline.render_page(art, profiles.embedded_cover_for(prof))[0]
    check('premise: the cover renders unlike a page of the book', as_cover != pipeline.render_page(art, prof)[0])
    got, z = pages(b''.join(_cbz.repack_iter(_io.BytesIO(raw), prof, cover=art)))
    check(
        'a cover outside the archive is prepended',
        len(got) == len(base) + 1 and got[0] == '0000.png',
        f'{base} -> {got}',
    )
    check(
        'the prepended page is that cover, rendered as a cover',
        z.read(got[0]) == as_cover,
    )

    class Counted(_io.BytesIO):
        taken = 0

        def read(self, size=-1):
            out = super().read(size)
            self.taken += len(out)
            return out

    noise = np.random.default_rng(3).integers(0, 256, (1400, 1000), dtype=np.uint8)
    heavy = pyvips.Image.new_from_memory(noise.tobytes(), 1000, 1400, 1, 'uchar').pngsave_buffer()
    held = _io.BytesIO()
    with _zf.ZipFile(held, 'w') as zz:
        zz.writestr('p001.png', heavy)
        zz.writestr('p002.png', art)
    whole = len(held.getvalue())
    counted = Counted(held.getvalue())
    got_heavy, _ = pages(b''.join(_cbz.repack_iter(counted, prof, 1, cover=art)))
    check('premise: page 1 is most of the archive', len(heavy) > whole * 0.9, f'{len(heavy)} of {whole} bytes')
    check(
        'premise: the cover is prepended ahead of both its pages',
        len(got_heavy) == 3 and got_heavy[0].startswith('0000.'),
        f'{got_heavy}',
    )
    check(
        'and page 1 is read from the archive once, though it was compared with the cover first',
        counted.taken < whole + len(heavy) // 2,
        f'{counted.taken} bytes read of a {whole} byte archive',
    )

    same, _ = pages(b''.join(_cbz.repack_iter(_io.BytesIO(raw), prof, cover=thumb)))
    check(
        'a cover that is already page 1 is not prepended',
        same == base,
        f'{base} -> {same}',
    )

    bad, _ = pages(b''.join(_cbz.repack_iter(_io.BytesIO(raw), prof, cover=b'not an image')))
    check('an unreadable cover is ignored, not fatal', bad == base, f'{base} -> {bad}')

    tw = prof.width
    th = round(tw * prof.aspect)
    sa = np.full((420, 300), 245, np.uint8)
    sa[40:380, 30:270] = np.tile(np.linspace(10, 240, 240).astype(np.uint8), (340, 1))
    sa[150:250, 90:210] = 20
    small = pyvips.Image.new_from_memory(sa.tobytes(), 300, 420, 1, 'uchar').pngsave_buffer()
    capped = pipeline._geometry(small, prof, tw, th, mono=True)
    lifted = pipeline._geometry(small, profiles.embedded_cover_for(prof), tw, th, mono=True)

    rejected = []
    for _name, _dev in profiles.PROFILES.items():
        if said := _refusal(profiles.embedded_cover_for(_dev)):
            rejected.append(f'{_name}: {said}')
    check(
        'every embedded-cover profile still passes the validator',
        not rejected,
        f'{len(rejected)} rejected: ' + '; '.join(rejected[:2]),
    )

    def covered(g):
        return (g.content[2] * g.content[3]) / float(tw * th)

    check(
        'an uncapped cover fills much more of the panel',
        covered(lifted) > covered(capped) * 1.5,
        f'{covered(capped):.1%} capped vs {covered(lifted):.1%} uncapped',
    )
    check(
        'and it is still exactly the panel geometry',
        (lifted.image.width, lifted.image.height) == (tw, th),
        f'{lifted.image.width}x{lifted.image.height}',
    )
    as_cover = pipeline.render_page(small, profiles.embedded_cover_for(prof))[0]
    as_page = pipeline.render_page(small, prof)[0]
    tiny = _io.BytesIO()
    with _zf.ZipFile(tiny, 'w') as zz:
        for i in range(2):
            zz.writestr(f'p{i:03d}.png', small)
    tiny_raw = tiny.getvalue()
    got3, z3 = pages(b''.join(_cbz.repack_iter(_io.BytesIO(tiny_raw), prof)))
    check('premise: a small page IS affected by the cap, so this fixture can tell', as_page != as_cover)
    check('ordinary pages keep the enlargement cap', z3.read(got3[0]) == as_page)

    opaque = pyvips.Image.new_from_buffer(page1, '')
    flat = opaque.copy()
    rgb = flat.colourspace('srgb')
    a16 = np.ndarray(buffer=flat.write_to_memory(), dtype=np.uint8, shape=(flat.height, flat.width))
    encodings = {
        'grey8 png': flat.pngsave_buffer(),
        'rgb8 png': rgb.pngsave_buffer(),
        'rgba8 png': rgb.bandjoin(255).pngsave_buffer(),
        'grey+alpha png': flat.bandjoin(255).pngsave_buffer(),
        'cmyk jpeg': rgb.colourspace('cmyk').jpegsave_buffer(Q=92),
        'grey16 png': (
            pyvips.Image.new_from_memory((a16.astype(np.uint16) * 257).tobytes(), flat.width, flat.height, 1, 'ushort')
            .copy(interpretation='grey16')
            .pngsave_buffer()
        ),
    }
    ref = pipeline._norm_grid(encodings['grey8 png'])
    for label, blob in encodings.items():
        if label != 'grey8 png':
            corr = float((pipeline._norm_grid(blob) * ref).mean())
            check(f'{label} grids the same as plain 8-bit grey', corr > 0.99, f'corr={corr:.3f}')
        check(f'{label} is the same picture as the page', pipeline.same_picture(blob, page1))

    alpha_cbz = _io.BytesIO()
    with _zf.ZipFile(alpha_cbz, 'w') as z:
        z.writestr('p000.png', encodings['rgba8 png'])
        z.writestr('p001.jpg', fake_page(1))
    a_cover = opaque.colourspace('srgb').thumbnail_image(160).jpegsave_buffer(Q=50)
    a_pages, _ = pages(b''.join(_cbz.repack_iter(_io.BytesIO(alpha_cbz.getvalue()), prof, cover=a_cover)))
    check(
        'a transparent page 1 does not get its own cover prepended',
        len(a_pages) == 2,
        f'{a_pages}',
    )


def check_cover_token() -> None:
    url, cover = 'http://h/book.cbz', 'http://h/cover.jpg'
    check(
        'a two-URL token round-trips',
        rewrite.decode_parts(encode_token(url, cover)) == (url, cover),
        f'{rewrite.decode_parts(encode_token(url, cover))}',
    )
    check(
        'a one-URL token still decodes, with no cover',
        rewrite.decode_parts(encode_token(url)) == (url, None),
    )
    check(
        'decode_token ignores the cover half',
        rewrite.decode_token(encode_token(url, cover)) == url,
    )

    ctx = rewrite.Ctx(profile='kobo-clara-hd-2e-bw', public_base='http://p', base_url='http://up/f')
    feed = (
        b'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">'
        b'<link rel="self" href="/self"/>'
        b'<entry><title>b</title>'
        b'<link rel="http://opds-spec.org/image/thumbnail" href="/thumb.jpg"/>'
        b'<link rel="http://opds-spec.org/image" href="/cover.jpg"/>'
        b'<link rel="http://opds-spec.org/acquisition" '
        b'type="application/vnd.comicbook+zip" href="/book.cbz"/>'
        b'</entry></feed>'
    )
    out = rewrite.rewrite_atom(feed, ctx, 'image/png').decode()
    dl = re.search(r'/dl/([\w-]+)', out).group(1)
    _got_url, got_cover = rewrite.decode_parts(dl)
    check(
        'the dl token carries the entry cover: the full image, not the thumbnail, at the origin',
        got_cover == 'http://up/cover.jpg',
        f'{got_cover!r}',
    )
    multi = feed.replace(
        b'rel="http://opds-spec.org/image"',
        b'rel="http://opds-spec.org/image related"',
    )
    out_multi = rewrite.rewrite_atom(multi, ctx, 'image/png').decode()
    multi_cover = rewrite.decode_parts(re.search(r'/dl/([\w-]+)', out_multi).group(1))[1]
    check(
        'a multi-valued rel still yields the cover',
        multi_cover == 'http://up/cover.jpg',
        f'{multi_cover!r}',
    )

    self_tok = re.search(r'/f/([\w-]+)', out).group(1)
    check(
        'a feed-level link carries no cover',
        rewrite.decode_parts(self_tok)[1] is None,
        f'{rewrite.decode_parts(self_tok)}',
    )

    pub = json.dumps(
        {
            'metadata': {'title': 'b'},
            'publications': [
                {
                    'metadata': {'title': 'b'},
                    'images': [{'href': '/cover.jpg', 'type': 'image/jpeg'}],
                    'links': [
                        {
                            'href': '/book.cbz',
                            'type': 'application/vnd.comicbook+zip',
                            'rel': 'http://opds-spec.org/acquisition',
                        }
                    ],
                }
            ],
        }
    ).encode()
    jout = json.loads(rewrite.rewrite_json(pub, ctx, 'image/png'))
    jtok = re.search(r'/dl/([\w-]+)', jout['publications'][0]['links'][0]['href']).group(1)
    check(
        'an OPDS 2.0 publication ties its cover to its download',
        rewrite.decode_parts(jtok)[1] == 'http://up/cover.jpg',
        f'{rewrite.decode_parts(jtok)}',
    )


def check_concurrency_defaults() -> None:
    import os as _os

    check(
        'no more than two renders may be inside an FFT at once',
        pipeline._FFT_SLOTS._initial_value == 2,
        f'{pipeline._FFT_SLOTS._initial_value} slot(s)',
    )
    saved = dict(vars(settings_mod))
    fresh = {k: v for k, v in _os.environ.items() if k != 'RENDER_WORKERS'}
    with mock.patch.dict(_os.environ, fresh, clear=True):
        reloaded = importlib.reload(settings_mod).settings
        check(
            'RENDER_WORKERS defaults to 3',
            reloaded.render_workers == 3,
            f'{reloaded.render_workers}',
        )
        check(
            'settings and imaging agree on the page-worker default',
            reloaded.repack_page_workers == cbz.DEFAULT_PAGE_WORKERS,
            f'settings {reloaded.repack_page_workers}, cbz {cbz.DEFAULT_PAGE_WORKERS}',
        )
        check(
            'REPACK_WORKERS defaults to 2',
            reloaded.repack_workers == 2,
            f'{reloaded.repack_workers}',
        )
    silly = {'RENDER_WORKERS': '0', 'REPACK_WORKERS': '-3', 'REPACK_PAGE_WORKERS': '0', 'PREFETCH': '-2'}
    with mock.patch.dict(_os.environ, silly):
        reloaded = importlib.reload(settings_mod).settings
        counts = (reloaded.render_workers, reloaded.repack_workers, reloaded.repack_page_workers, reloaded.prefetch)
        check(
            'a worker count of zero or less is raised to one, and prefetch to none', counts == (1, 1, 1, 0), f'{counts}'
        )
    budgets = {}
    unset = {k: v for k, v in _os.environ.items() if k != 'REPACK_PAGE_WORKERS'}
    with mock.patch.dict(_os.environ, unset, clear=True):
        for n in (1, 2, 4, 6, 8, 12, 16, 32, 128):
            with mock.patch.object(cores, 'available', lambda n=n: n):
                budgets[n] = importlib.reload(settings_mod).settings.repack_page_workers
        _os.environ['REPACK_PAGE_WORKERS'] = '5'
        with mock.patch.object(cores, 'available', lambda: 32):
            overridden = importlib.reload(settings_mod).settings.repack_page_workers
    check(
        'page workers default to half the CPUs, never fewer than 3 nor more than 8',
        budgets == {1: 3, 2: 3, 4: 3, 6: 3, 8: 4, 12: 6, 16: 8, 32: 8, 128: 8},
        f'{budgets}',
    )
    check('and REPACK_PAGE_WORKERS still sets them', overridden == 5, f'{overridden}')
    vars(settings_mod).update(saved)
    check('the reloads leave the settings the app holds in place', settings_mod.settings is app_mod.settings)

    want = pipeline.vips_threads(cores.available())
    check(
        'libvips threads are set at import from the CPUs this process may use',
        pyvips.concurrency_get() == want,
        f'{cores.available()} CPUs, wanted {want}, libvips reports {pyvips.concurrency_get()}',
    )
    for n, expect in ((1, 2), (2, 2), (4, 2), (8, 4), (16, 8), (32, 8), (128, 8)):
        got = pipeline.vips_threads(n)
        check(f'{n} cores would give {expect} threads', got == expect, f'got {got}')

    before = pyvips.concurrency_get()
    try:
        with mock.patch.dict(_os.environ, {}):
            _os.environ.pop('VIPS_CONCURRENCY', None)
            with mock.patch.object(cores, 'available', lambda: 6):
                pipeline._size_vips()
            budgeted = pyvips.concurrency_get()
            _os.environ['VIPS_CONCURRENCY'] = '5'
            with mock.patch.object(cores, 'available', lambda: 16):
                pipeline._size_vips()
            overridden = pyvips.concurrency_get()
    finally:
        pyvips.concurrency_set(before)
    check(
        'libvips follows the CPU budget, not the machine, and VIPS_CONCURRENCY still wins',
        (budgeted, overridden) == (3, 3),
        f'6 CPUs -> {budgeted} threads; with VIPS_CONCURRENCY set and 16 CPUs -> {overridden}',
    )

    import rapidocr_onnxruntime as _ocr

    asked: list = []

    class _Recorder:
        def __init__(self, **kw):
            asked.append(kw.get('intra_op_num_threads'))

    held = folio._engine, folio._engine_failed
    try:
        for budget in (32, 2):
            folio._engine, folio._engine_failed = None, False
            with (
                mock.patch.object(_ocr, 'RapidOCR', _Recorder),
                mock.patch.object(cores, 'available', lambda b=budget: b),
            ):
                folio._reader()
    finally:
        folio._engine, folio._engine_failed = held
    check(
        'the OCR engine runs on four threads, or fewer where fewer CPUs are allowed',
        asked == [4, 2],
        f'32 CPUs, 2 CPUs -> {asked}',
    )


def check_cache_default() -> None:
    saved = dict(vars(settings_mod))
    local = pathlib.Path(TMP) / 'Local App Data'
    home = pathlib.Path(TMP) / 'home'
    xdg = pathlib.Path(TMP) / 'xdg cache'
    unset = {k: v for k, v in os.environ.items() if k not in ('CACHE_DIR', 'SPOOL_DIR', 'XDG_CACHE_HOME')} | {
        'LOCALAPPDATA': str(local),
        'HOME': str(home),
        'USERPROFILE': str(home),
    }
    found = {}
    with mock.patch.dict(os.environ, unset, clear=True):
        for platform in ('win32', 'linux'):
            with mock.patch.object(sys, 'platform', platform):
                s = importlib.reload(settings_mod).settings
                found[platform] = (s.cache_dir, pathlib.Path(s.spool_dir))
        os.environ['XDG_CACHE_HOME'] = str(xdg)
        with mock.patch.object(sys, 'platform', 'linux'):
            s = importlib.reload(settings_mod).settings
            found['xdg'] = (s.cache_dir, pathlib.Path(s.spool_dir))
        os.environ['CACHE_DIR'] = str(pathlib.Path(TMP) / 'chosen')
        with mock.patch.object(sys, 'platform', 'win32'):
            s = importlib.reload(settings_mod).settings
            chosen = (s.cache_dir, pathlib.Path(s.spool_dir))
    vars(settings_mod).update(saved)
    want = local / 'Inksetter' / 'cache'
    check(
        'on Windows the cache and the spool default to the local app data',
        found['win32'] == (want, want),
        f'{found["win32"]}',
    )
    check(
        'elsewhere they default to the XDG cache home, or ~/.cache without one',
        found['linux'] == (home / '.cache' / 'Inksetter',) * 2 and found['xdg'] == (xdg / 'Inksetter',) * 2,
        f'{found["linux"]}, with XDG_CACHE_HOME {found["xdg"]}',
    )
    docker = (pathlib.Path(entry.__file__).parents[1] / 'Dockerfile').read_text(encoding='utf-8')
    check(
        'and Docker points CACHE_DIR at the volume it mounts',
        re.search(r'^\s*(ENV\s+)?CACHE_DIR="?/cache"?\s*\\?\s*$', docker, re.M) is not None
        and re.search(r'^VOLUME \["/cache"\]', docker, re.M) is not None,
    )
    check(
        'and CACHE_DIR still wins on Windows',
        chosen == (pathlib.Path(TMP) / 'chosen',) * 2,
        f'{chosen}',
    )
    check('the reloads leave the settings the app holds in place', settings_mod.settings is app_mod.settings)


def _load_or_error(path: pathlib.Path) -> dict | str:
    try:
        return entry.load(path)
    except entry.ConfigError as exc:
        return str(exc)


def check_settings_file() -> None:
    root = pathlib.Path(TMP) / 'settings file'
    root.mkdir()
    path = root / 'inksetter.toml'

    places = {}
    with mock.patch.dict(os.environ, {'LOCALAPPDATA': str(root / 'Local'), 'XDG_CONFIG_HOME': str(root / 'xdg')}):
        for platform in ('win32', 'linux'):
            with mock.patch.object(sys, 'platform', platform):
                places[platform] = entry.config_path()
    check(
        'the settings file is in the local app data on Windows, and in the XDG config home elsewhere',
        {k: str(v) for k, v in places.items()}
        == {
            'win32': str(root / 'Local' / 'Inksetter' / 'inksetter.toml'),
            'linux': str(root / 'xdg' / 'Inksetter' / 'inksetter.toml'),
        },
        f'{places}',
    )

    path.write_bytes(
        '\ufeffupstream_catalog = "http://kavita:5000/api/opds/key"\n'
        "port = 8081\nocr_enabled = false\nCACHE_DIR = 'D:\\Books\\cache'\n".encode()
    )
    values = _load_or_error(path)
    check(
        'a file saved with a byte-order mark reads, keys in either case, true and false spelt as the proxy reads them',
        values
        == {
            'UPSTREAM_CATALOG': 'http://kavita:5000/api/opds/key',
            'PORT': '8081',
            'OCR_ENABLED': 'false',
            'CACHE_DIR': 'D:\\Books\\cache',
        },
        f'{values}',
    )
    check('a missing file is no settings at all', entry.load(root / 'absent.toml') == {})

    refused = {}
    for label, text in (
        ('an unknown key', 'prot = 8081\n'),
        ('a list', 'port = [8081]\n'),
        ('a fraction', 'cache_max_bytes = 8e9\n'),
        ('a table', '[upstream_catalog]\nurl = "http://x"\n'),
        ('a path failing as an escape', 'cache_dir = "D:\\Books\\cache"\n'),
        ('a path failing as a \\U escape', 'x = 1\ncache_dir = "C:\\Users\\me\\cache"\n'),
        ('a path read as a newline', 'cache_dir = "D:\\new"\n'),
    ):
        path.write_text(text, encoding='utf-8')
        refused[label] = _load_or_error(path)
    accepted = [label for label, got in refused.items() if not isinstance(got, str)]
    check('the file refuses what no setting can take', not accepted, f'accepted {accepted}')
    check(
        'and names the key it does not know', "'prot'" in str(refused['an unknown key']), f'{refused["an unknown key"]}'
    )
    unhinted = [label for label in list(refused)[4:] if 'single quotes' not in str(refused[label])]
    check('and says where a Windows path goes', not unhinted, f'no hint for {unhinted}')
    check('but not when the mistake is something else', 'single quotes' not in str(refused['a list']))

    with mock.patch.dict(os.environ, {'PORT': '9000', 'PUBLIC_BASE': ''}):
        os.environ.pop('UPSTREAM_CATALOG', None)
        os.environ.pop('LOG_LEVEL', None)
        entry.apply({'PORT': '8081', 'UPSTREAM_CATALOG': 'http://kavita:5000/api/opds/key'})
        applied = (os.environ['PORT'], os.environ['UPSTREAM_CATALOG'])
        entry.apply({'PUBLIC_BASE': 'http://proxy.lan', 'LOG_LEVEL': ''})
        empties = (os.environ['PUBLIC_BASE'], 'LOG_LEVEL' in os.environ)
    check(
        'a variable set in the environment wins over the file, and the file fills in the rest',
        applied == ('9000', 'http://kavita:5000/api/opds/key'),
        f'{applied}',
    )
    check(
        'an empty value is unset on either side: the file fills an empty variable, and sets nothing with one',
        empties == ('http://proxy.lan', False),
        f'{empties}',
    )

    path.write_text(entry.TEMPLATE, encoding='utf-8')
    shipped = _load_or_error(path)
    path.write_text(re.sub(r'(?m)^# (\w+ = )', r'\1', entry.TEMPLATE), encoding='utf-8')
    examples = _load_or_error(path)
    check('the template sets an empty catalog and nothing else', shipped == {'UPSTREAM_CATALOG': ''}, f'{shipped}')
    check(
        'and every example in it is a setting, reads as written, and shows the default where it has one',
        examples == {'UPSTREAM_CATALOG': '', 'HOST': '0.0.0.0', 'PORT': '8080', 'OCR_ENABLED': 'false'},
        f'{examples}',
    )

    read = set()
    for source in pathlib.Path(entry.__file__).parent.rglob('*.py'):
        text = source.read_text(encoding='utf-8')
        read |= set(re.findall(r"environ\.get\(\s*['\"]([A-Z_]+)['\"]", text))
        read |= set(re.findall(r"environ\[\s*['\"]([A-Z_]+)['\"]\s*\]", text))
        read |= set(re.findall(r"_int\(\s*['\"]([A-Z_]+)['\"]", text))
    read -= {'LOCALAPPDATA', 'XDG_CONFIG_HOME', 'XDG_CACHE_HOME'}
    check(
        'the settings file takes every environment variable the proxy reads, and nothing else',
        read == entry.SETTING_NAMES,
        f'unknown to it {sorted(read - entry.SETTING_NAMES)}, read nowhere {sorted(entry.SETTING_NAMES - read)}',
    )

    local = root / 'first start'
    made = local / 'Inksetter' / 'inksetter.toml'
    opened, served, own = [], [], [True]
    bare = {k: v for k, v in os.environ.items() if k not in entry.SETTING_NAMES} | {
        'LOCALAPPDATA': str(local),
        'HOME': str(root / 'home'),
        'USERPROFILE': str(root / 'home'),
    }
    with (
        mock.patch.dict(os.environ, bare, clear=True),
        mock.patch.object(sys, 'platform', 'win32'),
        mock.patch.object(entry, '_own_console', lambda: own[0]),
        mock.patch.object(entry, '_edit', opened.append),
        mock.patch.object(uvicorn, 'run', lambda _app, **kw: served.append(kw)),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        first = entry.main()
        written = made.read_text(encoding='utf-8') if made.exists() else None
        made.parent.mkdir(parents=True, exist_ok=True)
        made.write_text(entry.TEMPLATE + '# mine\n', encoding='utf-8')
        again = entry.main()
        kept = made.read_text(encoding='utf-8').endswith('# mine\n')
        own[0] = False
        from_terminal = entry.main()
        made.write_text(
            'upstream_catalog = "http://kavita:5000/api/opds/key"\nhost = "127.0.0.1"\nport = 8081\n', encoding='utf-8'
        )
        started = entry.main()
        os.environ['PORT'] = '9000'
        overridden = entry.main()
        os.environ['PORT'] = 'eighty'
        bad_port = entry.main()
        made.write_text('prot = 8081\n', encoding='utf-8')
        os.environ.pop('PORT')
        bad_file = entry.main()
    check(
        'with no catalog anywhere the first start writes the template, opens it and stops',
        (first, written, opened[:1]) == (1, entry.TEMPLATE, [made]),
        f'exit {first}, template written {written == entry.TEMPLATE}, opened {opened[:1]}',
    )
    check(
        'a later start with the catalog still empty keeps the file as it is and opens it again',
        (again, kept, len(opened)) == (1, True, 2),
        f'exit {again}, kept {kept}, opened {len(opened)} times',
    )
    check(
        'from a terminal it only says so: no editor is opened',
        (from_terminal, len(opened)) == (1, 2),
        f'exit {from_terminal}, opened {len(opened)} times',
    )
    check(
        'with the catalog in the file the proxy starts where the file says, and PORT in the environment wins',
        (started, overridden, served)
        == (0, 0, [{'host': '127.0.0.1', 'port': 8081}, {'host': '127.0.0.1', 'port': 9000}]),
        f'exits {started}, {overridden}; served {served}',
    )
    check(
        'a PORT that is not a number, or a file it cannot take, stops it before it starts',
        (bad_port, bad_file, len(served)) == (1, 1, 2),
        f'exits {bad_port}, {bad_file}; served {len(served)} times',
    )

    def _raise(exc):
        def main():
            raise exc

        return main

    ends = {}
    for label, main, is_own in (
        ('a failure in its own window', lambda: 1, True),
        ('a clean stop in its own window', lambda: 0, True),
        ('uvicorn failing to start', _raise(SystemExit(3)), True),
        ('a crash', _raise(RuntimeError('boom')), True),
        ('a failure in a terminal', lambda: 1, False),
    ):
        paused = []
        with (
            mock.patch.object(entry, 'main', main),
            mock.patch.object(entry, '_own_console', lambda is_own=is_own: is_own),
            mock.patch('builtins.input', paused.append),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            try:
                entry.run()
                code = None
            except SystemExit as exc:
                code = exc.code
        ends[label] = (code, bool(paused))
    check(
        'a window of its own stays open after a failure, never after a clean stop or in a terminal',
        ends
        == {
            'a failure in its own window': (1, True),
            'a clean stop in its own window': (0, False),
            'uvicorn failing to start': (3, True),
            'a crash': (1, True),
            'a failure in a terminal': (1, False),
        },
        f'{ends}',
    )


def check_cpu_budget() -> None:
    n = os.process_cpu_count() or 4

    def budget(files: dict[str, str]) -> int:
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            for name, text in files.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(text)
            return cores.available(root)

    check('premise: this machine has more CPUs than the quotas below grant', n > 2, f'{n}')
    cases = [
        ('no cgroup files', {}, n),
        ('v2 without a quota', {'cpu.max': 'max 100000\n'}, n),
        ('a v2 quota of 1.5 CPUs', {'cpu.max': '150000 100000\n'}, 2),
        ('a v2 quota of half a CPU', {'cpu.max': '50000 100000\n'}, 1),
        ('a v2 quota beyond the machine', {'cpu.max': f'{(n + 8) * 100000} 100000\n'}, n),
        ('v1 without a quota', {'cpu/cpu.cfs_quota_us': '-1\n', 'cpu/cpu.cfs_period_us': '100000\n'}, n),
        ('a v1 quota of 2 CPUs', {'cpu/cpu.cfs_quota_us': '200000\n', 'cpu/cpu.cfs_period_us': '100000\n'}, 2),
        ('an unreadable quota', {'cpu.max': 'garbage\n'}, n),
        ('a zero period', {'cpu.max': '100000 0\n'}, n),
    ]
    wrong = [f'{label}: {got}, wanted {want}' for label, files, want in cases if (got := budget(files)) != want]
    check(
        'the CPU budget is the container quota, v1 or v2, rounded up, and never more than the machine',
        not wrong,
        '; '.join(wrong),
    )


def check_pipeline_version() -> None:
    prof = profiles.PROFILES['kobo-clara-hd-2e-bw']
    key = cache_mod.render_key('http://x/p/1', prof, None)
    real = cache_mod.PIPELINE_VERSION
    cache_mod.PIPELINE_VERSION = f'{real}-next'
    try:
        bumped = cache_mod.render_key('http://x/p/1', prof, None)
    finally:
        cache_mod.PIPELINE_VERSION = real
    check('bumping PIPELINE_VERSION changes the render key', bumped != key)


def check_png_compression() -> None:
    from inksetter.cache import render_key as _rk

    prof = profiles.PROFILES['kobo-clara-hd-2e-bw']
    check('default png_compression is 6', prof.png_compression == 6, str(prof.png_compression))

    for bad in (-1, 10):
        said = _refusal(dataclasses.replace(prof, png_compression=bad))
        check(f'png_compression={bad} rejected', 'png_compression' in said, said[:60] or 'validate accepted it')

    check(
        'png_compression reaches the cache key',
        _rk('http://u/p', prof, None) != _rk('http://u/p', dataclasses.replace(prof, png_compression=9), None),
    )

    page = fake_page(3, 1200, 1840)
    for label, base in (('png4', prof), ('png8', dataclasses.replace(prof, fmt='png8'))):
        lo, _ = pipeline.render_page(page, dataclasses.replace(base, png_compression=1))
        hi, _ = pipeline.render_page(page, dataclasses.replace(base, png_compression=9))
        check(f'png_compression changes {label} output size', len(lo) > len(hi), f'{len(lo)} vs {len(hi)}')
        a = pyvips.Image.new_from_buffer(lo, '')
        b = pyvips.Image.new_from_buffer(hi, '')
        ident = np.array_equal(
            np.ndarray(buffer=a.write_to_memory(), dtype=np.uint8, shape=(a.height, a.width, a.bands)),
            np.ndarray(buffer=b.write_to_memory(), dtype=np.uint8, shape=(b.height, b.width, b.bands)),
        )
        check(f'png_compression leaves {label} pixels untouched', ident)


def check_upscale_kernel() -> None:
    prof = profiles.PROFILES['kobo-clara-hd-2e-bw']

    check(
        'every shipped profile enlarges bicubic',
        all(q.upscale_kernel == 'cubic' for q in profiles.PROFILES.values()),
        f'{sorted({q.upscale_kernel for q in profiles.PROFILES.values()})}',
    )

    def pixels(im):
        return np.ndarray(buffer=im.write_to_memory(), dtype=np.uint8, shape=(im.height, im.width, im.bands))

    small = pyvips.Image.new_from_buffer(fake_page(4, 700, 1000), '')
    plain = dataclasses.replace(prof, autocrop=False, strip_folio=False)
    g = pipeline._geometry(b'', plain, prof.width, prof.height, mono=True, page=small)
    got = g.image.crop(*g.content)
    want = small.resize(g.upscale, kernel='cubic')
    check('premise: the page is enlarged', g.upscale > 1.2, f'{g.upscale:.3f}')
    check(
        'and an enlarged page is exactly what bicubic makes of it',
        (got.width, got.height) == (want.width, want.height) and np.array_equal(pixels(got), pixels(want)),
        f'{got.width}x{got.height} vs {want.width}x{want.height}',
    )

    strip = _strip_profile('kindle-scribe-colorsoft-webtoon')
    slice_ = pyvips.Image.new_from_buffer(fake_page(2, 800, 1000), '')
    widened = pipeline.fit_to_width(slice_, strip.width, strip)
    wanted = slice_.resize(strip.width / slice_.width, kernel='cubic')
    check(
        'the strip reader widens a webtoon slice bicubic too',
        (widened.width, widened.height) == (wanted.width, wanted.height)
        and np.array_equal(pixels(widened), pixels(wanted)),
        f'{widened.width}x{widened.height} vs {wanted.width}x{wanted.height}',
    )

    refused = []
    for kernel in sorted(profiles.UPSCALE_KERNELS):
        try:
            geom = pipeline._geometry(
                b'', dataclasses.replace(plain, upscale_kernel=kernel), prof.width, prof.height, mono=True, page=small
            )
            geom.image.copy_memory()
            pipeline.fit_to_width(slice_, strip.width, dataclasses.replace(strip, upscale_kernel=kernel)).copy_memory()
        except pyvips.Error:
            refused.append(kernel)
    check('every kernel the profiles accept is one resize takes', not refused, f'refused: {refused}')


def check_range_repack() -> None:
    import io as _io
    import zipfile as _zf

    from inksetter.opds.upstream import open_range

    base = 'http://127.0.0.1:8899/opds/v1.2'
    hdrs = {}

    before = dict(_RANGED)
    reader = open_range(f'{base}/ranged/file.cbz', hdrs)
    check('a range-serving origin yields a reader', reader is not None)
    if reader is None:
        return
    whole = _RANGED_BODY
    check('it knows the total length', reader._size == len(whole), f'{reader._size} vs {len(whole)}')
    front = reader.read(4)
    check('it reads from the front', front == whole[:4], f'{front!r}')
    reader.seek(-64, 2)
    check('it reads from the end, which is where a zip directory lives', reader.read(64) == whole[-64:])
    reader.seek(11)
    check('it honours an absolute seek', reader.read(9) == whole[11:20])
    reader.seek(5, 1)
    check('it honours a relative seek', reader.read(5) == whole[25:30])
    check('reading past the end returns nothing', (reader.seek(0, 2), reader.read(16))[1] == b'')

    z = _zf.ZipFile(reader)
    check(
        'zipfile reads the directory straight off the origin',
        sorted(z.namelist()) == sorted(_zf.ZipFile(_io.BytesIO(whole)).namelist()),
        f'{sorted(z.namelist())}',
    )
    try:
        entry, why = z.read('p001.jpg'), ''
    except Exception as exc:
        entry, why = None, f'{type(exc).__name__}: {exc}'
    check(
        'and an entry read that way is byte-identical',
        entry == _zf.ZipFile(_io.BytesIO(whole)).read('p001.jpg'),
        why,
    )
    fetched = _RANGED['bytes'] - before['bytes']
    check(
        'the whole file was never downloaded to do it',
        fetched < len(whole),
        f'{fetched} of {len(whole)} bytes fetched in {_RANGED["requests"] - before["requests"]} requests',
    )
    reader.close()
    check('closing is idempotent', (reader.close(), reader.closed)[1] is True)

    large = _RANGED_LARGE_BODY
    start = dict(_RANGED_LARGE)
    lr = open_range(f'{base}/ranged-large/file.cbz', hdrs)
    check('a reader for an archive of entries a megabyte and more', lr is not None)
    if lr is not None:
        local = _zf.ZipFile(_io.BytesIO(large))
        remote = _zf.ZipFile(lr)
        infos = sorted((i for i in remote.infolist() if not i.is_dir()), key=lambda i: cbz.natural_key(i.filename))
        check(
            'premise: most of its entries are a range block or more',
            sum(i.compress_size >= 1 << 20 for i in infos) >= 3,
            f'{[i.compress_size for i in infos]}',
        )
        try:
            got, why = [remote.read(i) for i in infos], ''
        except Exception as exc:
            got, why = [], f'{type(exc).__name__}: {exc}'
        check(
            'every entry read through the origin, in order, is byte-identical',
            got == [local.read(i.filename) for i in infos],
            why,
        )
        fetched = _RANGED_LARGE['bytes'] - start['bytes']
        asked = _RANGED_LARGE['requests'] - start['requests']
        check(
            'each byte of the archive is fetched about once: the archive and at most a block more',
            fetched <= len(large) + (1 << 20),
            f'{fetched / 2**20:.2f} MiB fetched for an archive of {len(large) / 2**20:.2f} MiB',
        )
        check(
            'in about one request an entry',
            asked <= len(infos) + 3,
            f'{asked} requests for {len(infos)} entries',
        )
        lr.close()

    check(
        'an origin that ignores Range yields no reader',
        open_range(f'{base}/norange/file.cbz', hdrs) is None,
    )
    check(
        'and neither does one that is not there',
        open_range(f'{base}/nothing-here.cbz', hdrs) is None,
    )

    elsewhere = 'http://localhost:8899/opds/v1.2/ranged/file.cbz'
    answers = httpx.get(elsewhere, headers={'range': 'bytes=0-0', 'accept-encoding': 'identity'}, timeout=10)
    check(
        'premise: the same server answers under another host name', answers.status_code == 206, f'{answers.status_code}'
    )
    check('a host outside the allow-list is refused a reader', open_range(elsewhere, hdrs) is None)
    check(
        'a 200 dressed up with a content-range is not a partial response',
        open_range(f'{base}/liar/file.cbz', hdrs) is None,
    )

    _BIG['yielded'] = 0
    check(
        'an origin that ignores Range still yields no reader',
        open_range(f'{base}/norange-big/file.cbz', hdrs) is None,
    )
    time.sleep(0.3)
    pulled = _BIG['yielded']
    check(
        'and the probe did not drag the whole file across to say so',
        pulled < _BIG_TOTAL // 4,
        f'{pulled / 1024**2:.1f} MB of {_BIG_TOTAL / 1024**2:.0f} MB pulled',
    )

    r2 = open_range(f'{base}/ranged/file.cbz', hdrs)
    check('a reader for the bounds checks', r2 is not None)
    if r2 is not None:
        r2.seek(r2._size - 100)
        try:
            tail = r2.read(4 << 20)
            over = None
        except Exception as exc:
            tail, over = None, f'{type(exc).__name__}: {exc}'
        check(
            'a read longer than what is left stops at the end',
            tail == whole[-100:],
            over or f'{len(tail or b"")} bytes',
        )
        r2.seek(0, 2)
        check('and a read at the very end asks for nothing', r2.read(4 << 20) == b'')
        r2.close()


def check_repack_streaming() -> None:
    import io as _io
    import zipfile as _zf

    from inksetter.imaging import cbz as _cbz

    prof = profiles.PROFILES['kobo-clara-hd-2e-bw']

    src = _io.BytesIO()
    with _zf.ZipFile(src, 'w') as z:
        z.writestr('ComicInfo.xml', '<ComicInfo/>')
        z.writestr('001.jpg', fake_page(1, 900, 1300))
        z.writestr('002.jpg', fake_page(2, 900, 1300))
        z.writestr('bad.jpg', b'not an image at all')
    raw = src.getvalue()

    try:
        _cbz.repack_iter(_io.BytesIO(b'PK\x03\x04' + b'\x00' * 200), prof)
        check('repack_iter rejects not a zip up front', False, 'returned an iterator')
    except Exception as exc:
        check('repack_iter rejects not a zip up front', True, type(exc).__name__)

    streamed = b''.join(_cbz.repack_iter(_io.BytesIO(raw), prof))
    sz = _zf.ZipFile(_io.BytesIO(streamed))
    check('streamed archive is a valid zip', sz.testzip() is None)
    expected = [
        ('0001.png', pipeline.render_page(fake_page(1, 900, 1300), prof)[0]),
        ('0002.png', pipeline.render_page(fake_page(2, 900, 1300), prof)[0]),
        ('0003.jpg', b'not an image at all'),
        ('ComicInfo.xml', b'<ComicInfo/>'),
    ]
    check(
        'streamed archive holds exactly the expected entries, in reading order',
        sz.namelist() == [nm for nm, _ in expected],
        f'{sz.namelist()}',
    )
    wrong = [nm for nm, want in expected if nm in sz.namelist() and sz.read(nm) != want]
    check('every streamed entry is byte-for-byte the rendered page', not wrong, f'differ: {wrong}')

    renders = [0]
    real_render = _cbz.render_page

    def counting(*args, **kwargs):
        renders[0] += 1
        return real_render(*args, **kwargs)

    _cbz.render_page = counting
    try:
        it = _cbz.repack_iter(_io.BytesIO(raw), prof, 1)
        first = next(it)
        at_first = renders[0]
        rest = b''.join(it)
    finally:
        _cbz.render_page = real_render
    check(
        'the first piece of the archive arrives before every page is rendered',
        len(first) > 0 and len(rest) > 0 and at_first < renders[0],
        f'{at_first} of {renders[0]} renders done, {len(first)} bytes then {len(rest)}',
    )


def _off_board():
    from inksetter import status

    return status.Download(app_mod.board, 'suite', 'suite', lambda **_: None)


async def check_repack_slot() -> None:
    import io as _io
    import zipfile as _zf

    from inksetter import app as _app
    from inksetter.imaging import cbz as _cbz

    prof = profiles.PROFILES['kobo-clara-hd-2e-bw']
    src = _io.BytesIO()
    with _zf.ZipFile(src, 'w') as z:
        for i in range(6):
            z.writestr(f'{i:03d}.jpg', fake_page(i, 700, 1000))
    raw = src.getvalue()

    def free_slots() -> int:
        return _app.repack_slots._value

    budget = free_slots()
    check('repack slots start free', budget >= 1, f'{budget} free')

    async def settled(done, timeout: float = 3.0) -> bool:
        waited = 0.0
        while not done() and waited < timeout:
            await asyncio.sleep(0.02)
            waited += 0.02
        return bool(done())

    body = _io.BytesIO(raw)
    gen = _app._repacking(_cbz.repack_iter(_io.BytesIO(raw), prof), body, _off_board())
    first = await gen.__anext__()
    check('streamed response yields before it finishes', len(first) > 0, f'{len(first)} bytes')
    await gen.aclose()
    check('spool is closed after the reader hangs up', await settled(lambda: body.closed))
    check(
        'slot is free after the reader hangs up mid-repack',
        free_slots() == budget,
        f'{free_slots()} of {budget}',
    )

    body2 = _io.BytesIO(raw)
    gen2 = _app._repacking(_cbz.repack_iter(_io.BytesIO(raw), prof), body2, _off_board())
    whole = b''.join([blk async for blk in gen2])
    check('fully drained stream is a valid zip', _zf.ZipFile(_io.BytesIO(whole)).testzip() is None)
    check('slot is free after a completed repack', free_slots() == budget, f'{free_slots()} of {budget}')
    check('spool is closed after a completed repack', await settled(lambda: body2.closed))

    wound = threading.Event()

    def slow_to_close():
        try:
            while True:
                yield b'x'
        finally:
            time.sleep(0.8)
            wound.set()

    body3 = _io.BytesIO()
    gen3 = _app._repacking(slow_to_close(), body3, _off_board())
    await gen3.__anext__()
    gaps = []

    async def ticker():
        last = time.perf_counter()
        for _ in range(10):
            await asyncio.sleep(0.02)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    tick = asyncio.create_task(ticker())
    await asyncio.sleep(0.01)
    begun = time.perf_counter()
    await gen3.aclose()
    took = time.perf_counter() - begun
    await tick
    check('hanging up does not wait for the repack to wind down', took < 0.3, f'{took:.2f} s')
    check('nor stall the event loop while it does', max(gaps) < 0.3, f'longest tick {max(gaps):.2f} s')
    check(
        'and the repack still winds down, off the loop',
        await asyncio.to_thread(wound.wait, 3.0) and await settled(lambda: body3.closed),
    )

    def slow_block():
        while True:
            time.sleep(0.4)
            yield b'y'

    busy = slow_block()
    body4 = _io.BytesIO()
    gen4 = _app._repacking(busy, body4, _off_board())
    pending = asyncio.create_task(gen4.__anext__())
    await asyncio.sleep(0.1)
    pending.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await pending
    check(
        'a hang-up mid-block closes the repack once that block is done',
        await settled(lambda: busy.gi_frame is None and body4.closed),
        f'generator closed: {busy.gi_frame is None}, spool closed: {body4.closed}',
    )


def check_every_profile_geometry() -> None:
    fixture = fake_page(7, 1600, 2400)
    wrong, levels_wrong = [], []
    for name, prof in sorted(profiles.PROFILES.items()):
        if prof.fmt == 'raw':
            continue
        blob, _ = pipeline.render_page(fixture, prof)
        im = pyvips.Image.new_from_buffer(blob, '')
        if (im.width, im.height) != (prof.width, prof.height):
            wrong.append(f'{name} wanted {prof.width}x{prof.height} got {im.width}x{im.height}')
        if prof.fmt == 'png4':
            grey = np.ndarray(
                buffer=im.colourspace('b-w').write_to_memory(),
                dtype=np.uint8,
                shape=(im.height, im.width),
            )
            if len(np.unique(grey)) > 16:
                levels_wrong.append(f'{name}: {len(np.unique(grey))} levels')

    check(
        'every profile renders at exactly its own geometry',
        not wrong,
        '; '.join(wrong) if wrong else f'{len(profiles.PROFILES)} profiles',
    )
    check('every png4 profile stays within 16 levels', not levels_wrong, '; '.join(levels_wrong))

    families = ('kobo-clara', 'kobo-libra', 'kindle-pw', 'kindle-oasis', 'kindle-scribe')
    bare = [f for f in families if f in profiles.PROFILES]
    check('no ambiguous family name is exposed', not bare, f'bare: {bare}')


def check_fft_backend() -> None:
    import scipy.fft as _spfft

    check(
        'the pipeline transforms are scipy.fft',
        pipeline.sfft is _spfft,
        getattr(pipeline.sfft, '__name__', repr(pipeline.sfft)),
    )
    transforms = sorted(set(re.findall(r'np\.fft\.(?!r?fftfreq\b)(\w+)\(', _pipeline_source())))
    check('numpy.fft is not used for transforms, only for frequency grids', not transforms, f'{transforms}')


def _pipeline_source() -> str:
    import inspect

    return inspect.getsource(pipeline)


def check_fft_padding() -> None:
    fast = pipeline._next_fast_len
    check('a 7-smooth length is left alone', fast(1440) == 1440 and fast(1920) == 1920)
    check('a large prime is padded away', fast(1986) == 2000 and fast(2648) == 2688, f'{fast(1986)}, {fast(2648)}')
    check('the padded length is never smaller', all(fast(k) >= k for k in range(1000, 1100)))
    worst = max(fast(k) / k for k in range(1000, 3000))
    check('padding never costs much', worst < 1.05, f'worst overshoot {worst:.3f}x')

    prof = profiles.PROFILES['kindle-scribe-colorsoft']
    src = pyvips.Image.new_from_buffer(fake_page(5, 900, 1200), '').colourspace('b-w')
    plane = src.thumbnail_image(prof.width, height=prof.height, size='force').cast('float')

    real = pipeline._next_fast_len
    try:
        got = pipeline._to_numpy(pipeline.defringe(plane, prof).cast('uchar')).astype(int)
        pipeline._next_fast_len = lambda k, limit=7: k  # noqa: ARG005
        pipeline._diagonal_attenuation.cache_clear()
        ref = pipeline._to_numpy(pipeline.defringe(plane, prof).cast('uchar')).astype(int)
    finally:
        pipeline._next_fast_len = real
        pipeline._diagonal_attenuation.cache_clear()
    d = np.abs(got - ref)
    check(
        'padded defringe matches unpadded within a level',
        d.max() <= 2,
        f'max {d.max()}, mean {d.mean():.4f}, pixels differing {100 * (d > 0).mean():.3f}%',
    )

    mono = profiles.PROFILES['kobo-clara-hd-2e-bw']
    h, w = 1203, 907
    yy, xx = np.mgrid[0:h, 0:w]
    tone = np.where((yy // 2 + xx // 2) % 2 == 0, 90.0, 170.0) + np.random.default_rng(4).uniform(-15, 15, (h, w))
    tone[: h // 6] = 255.0
    tone[h // 2 : h // 2 + 40, w // 8 : w - w // 8] = 0.0
    page = pyvips.Image.new_from_memory(np.clip(tone, 0, 255).astype(np.uint8).tobytes(), w, h, 1, 'uchar')

    def smooth(n: int) -> bool:
        for f in (2, 3, 5, 7):
            while n % f == 0:
                n //= f
        return n == 1

    shapes = []
    real_rfft2 = pipeline.sfft.rfft2

    def recording(a, *args, **kwargs):
        shapes.append(a.shape)
        return real_rfft2(a, *args, **kwargs)

    pipeline.sfft.rfft2 = recording
    try:
        got = pipeline._to_numpy(pipeline.descreen(page, mono, 0.3)).astype(int)
    finally:
        pipeline.sfft.rfft2 = real_rfft2
    check('premise: the page is no fast length itself', not (smooth(h) and smooth(w)), f'{w}x{h}')
    check(
        'descreen transforms the page padded to a 7-smooth size, never smaller',
        shapes and all(smooth(a) and smooth(b) and a >= h and b >= w for a, b in shapes),
        f'{shapes} for a {w}x{h} page',
    )
    pipeline._next_fast_len = lambda k, limit=7: k  # noqa: ARG005
    try:
        ref = pipeline._to_numpy(pipeline.descreen(page, mono, 0.3)).astype(int)
    finally:
        pipeline._next_fast_len = real
    check(
        'premise: descreen notches this screentone', got.std() < tone.std() - 5, f'{tone.std():.1f} -> {got.std():.1f}'
    )
    inner = np.abs(got - ref)[32:-32, 32:-32]
    check(
        'padded descreen matches unpadded within a level beyond 32 px of the edges',
        inner.max() <= 1,
        f'max {inner.max()}, mean {inner.mean():.4f}; whole page max {np.abs(got - ref).max()}',
    )

    handed = []
    real_ifft = pipeline.sfft.ifft

    def keeping(x, *args, **kwargs):
        handed.append(x.copy())
        return real_ifft(x, *args, **kwargs)

    plane = pipeline._to_numpy(page).astype(np.float32)
    pipeline.sfft.ifft = keeping
    try:
        mine = pipeline._descreen_plane(plane, max(mono.descreen_min_freq, 0.3 / 2.0), mono)
    finally:
        pipeline.sfft.ifft = real_ifft
    check(
        'premise: the notch hands its spectrum to the inverse', mine is not None and len(handed) == 1, f'{len(handed)}'
    )
    if mine is not None and handed:
        whole = pipeline.sfft.irfft2(handed[0], s=(real(h), real(w)))[:h, :w]
        gap = float(np.abs(mine - whole).max()) if mine.shape == whole.shape else float('inf')
        check(
            'the inverse in two passes is irfft2 to within a thousandth of a level',
            gap < 1e-3,
            f'shape {mine.shape} against {whole.shape}, largest difference {gap:.6f}',
        )


def check_big_panel_cap() -> None:
    raised = {n for n, p in profiles.PROFILES.items() if p.upscale_max > 2.0}
    check(
        'only the Scribe-class panels raise the cap',
        raised == {'kindle-scribe-1-2', 'kindle-scribe-3', 'kindle-scribe-colorsoft'},
        f'{sorted(raised)}',
    )
    check(
        'the smaller panels keep the conservative default',
        profiles.PROFILES['kobo-clara-hd-2e-bw'].upscale_max == 2.0
        and profiles.PROFILES['kindle-colorsoft-1-2'].upscale_max == 2.0,
    )
    ksc = profiles.PROFILES['kindle-scribe-colorsoft']
    check(
        'a chained base keeps the Kaleido fields as well as the cap',
        (ksc.upscale_max, ksc.panel, ksc.defringe, ksc.fmt) == (2.5, 'kaleido', 'diagonal', 'pngc'),
        f'{ksc.upscale_max} {ksc.panel} {ksc.defringe} {ksc.fmt}',
    )
    for name, (w, h), cap in (('kindle-scribe-3', (700, 1000), 2.5), ('kobo-clara-hd-2e-bw', (500, 690), 2.0)):
        prof = dataclasses.replace(profiles.PROFILES[name], autocrop=False, strip_folio=False)
        free = min(prof.width / w, prof.height / h)
        g = pipeline._geometry(fake_page(4, w, h), prof, prof.width, prof.height, True)
        check(f'premise: the page would enlarge {free:.2f}x on {name}, past the cap', free > cap + 0.05)
        check(f'{name} enlarges to its cap and no further', abs(g.upscale - cap) < 1e-9, f'upscale {g.upscale:.3f}')


def check_profile_source() -> None:
    shipped = importlib.resources.files('inksetter.imaging').joinpath('profiles.toml')

    def build(body: str):
        try:
            return profiles._build(body, 'test.toml'), None
        except ValueError as exc:
            return None, exc

    got, err = build(
        '[mixins.tiny]\nwidth = 600\nheight = 800\n'
        '[profiles.a]\nbase = "tiny"\ngamma = 1.3\n'
        '[profiles.b]\nbase = "a"\nusm_amount = 0.7\n'
    )
    if err:
        check('mixins and base chains resolve', False, str(err)[:70])
    else:
        check('a mixin supplies fields', got['a'].width == 600 and got['a'].gamma == 1.3, f'{got["a"].width}')
        check(
            'a base chain resolves through the mixin',
            (got['b'].width, got['b'].gamma, got['b'].usm_amount) == (600, 1.3, 0.7),
            f'{got["b"].width} {got["b"].gamma} {got["b"].usm_amount}',
        )
        check('a mixin is not itself a profile', 'tiny' not in got, f'{sorted(got)}')

    table = profiles._build(shipped.read_text(encoding='utf-8'), 'shipped')
    cc = table['kobo-clara-colour']
    check(
        'a shipped Kaleido profile inherits the mixin',
        (cc.panel, cc.fmt, cc.defringe, cc.saturation) == ('kaleido', 'pngc', 'diagonal', 1.45),
        f'panel={cc.panel} fmt={cc.fmt} defringe={cc.defringe} sat={cc.saturation}',
    )

    for label, body, needle in (
        ('base cycle', '[profiles.a]\nbase = "b"\n[profiles.b]\nbase = "a"\n', 'cycle'),
        ('unknown base', '[profiles.x]\nwidth = 9\nheight = 9\nbase = "nope"\n', 'unknown base'),
        ('mistyped section', '[profile.kobo-clara-hd-2e-bw]\ngamma = 1.2\n', 'unknown section'),
        ('name in both tables', '[mixins.dup]\ngamma = 1.1\n[profiles.dup]\nwidth = 9\nheight = 9\n', 'both'),
        ('profile with no size', '[profiles.sizeless]\ngamma = 1.1\n', 'missing'),
        ('profiles is a scalar', 'profiles = 3\n', 'table of tables'),
        ('a profile is a scalar', '[profiles]\nx = 3\n', 'must be a table'),
    ):
        got, err = build(body)
        check(f'profiles.toml {label} rejected', err is not None and needle in str(err), str(err or '')[:64])

    importlib.reload(profiles)
    shipped_names = set(tomllib.loads(shipped.read_text(encoding='utf-8'))['profiles']) - {'cover', 'cover-colour'}
    check(
        'the loaded table is exactly the shipped devices, the covers left off it',
        set(profiles.PROFILES) == shipped_names,
        f'{len(profiles.PROFILES)} loaded, {len(shipped_names)} shipped',
    )


LF = chr(10)


def _strip_profile(name: str = 'kindle-colorsoft-1-2-webtoon') -> profiles.Profile:
    return dataclasses.replace(profiles.PROFILES[name], fmt='pngc')


def _strip_cbz(heights, width=800, gutter=None, noise=0) -> bytes:
    gutters = [gutter] if isinstance(gutter, tuple) else list(gutter or [])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        z.writestr('ComicInfo.xml', '<ComicInfo/>')
        for i, h in enumerate(heights):
            yy, xx = np.mgrid[0:h, 0:width]
            rgb = np.full((h, width, 3), (240, 238, 232), np.uint8)
            rgb[(yy // 5 + xx // 5) % 3 == 0] = (40 + (i * 7) % 180, 90, 200 - (i * 5) % 150)
            rgb[((yy % 97) < 3) & (xx < width * 3 // 4)] = (25, 25, 30)
            for g in gutters:
                at, row = g[0], g[1]
                depth = g[2] if len(g) > 2 else 24
                colour = np.array(g[3] if len(g) > 3 else (255, 255, 255), np.int16)
                grain = g[4] if len(g) > 4 else noise
                if at == i:
                    span = rgb[row : row + depth]
                    jitter = np.random.default_rng(i).integers(0, grain + 1, span.shape)
                    span[:] = np.clip(colour - jitter, 0, 255).astype(np.uint8)
            z.writestr(
                f'{i:04d}.png', pyvips.Image.new_from_memory(rgb.tobytes(), width, h, 3, 'uchar').pngsave_buffer()
            )
    return buf.getvalue()


def _archive_of(*slices: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for i, a in enumerate(slices):
            im = pyvips.Image.new_from_memory(a.tobytes(), a.shape[1], a.shape[0], 3, 'uchar')
            z.writestr(f'{i:04d}.png', im.pngsave_buffer())
    return buf.getvalue()


def _strip_entries(blob: bytes):
    z = zipfile.ZipFile(io.BytesIO(blob))
    return cbz._entries(z, sorted(z.infolist(), key=lambda i: cbz.natural_key(i.filename)))


def _tiles(blob: bytes, prof: profiles.Profile):
    return (t for t in webtoon.strip_tiles(_strip_entries(blob), prof, {}) if t[0] == 'tile')


def _spread(rows: np.ndarray) -> np.ndarray:
    edge = round(rows.shape[1] * webtoon.STRIP_EDGE)
    inner = rows[:, edge : rows.shape[1] - edge].astype(np.int16)
    return inner.max(axis=(1, 2)) - inner.min(axis=(1, 2))


def _repeated(prev: np.ndarray, nxt: np.ndarray, most: int) -> int:
    for k in range(min(most, len(prev), len(nxt)), 0, -1):
        if np.array_equal(prev[-k], nxt[0]) and np.array_equal(prev[-k:], nxt[:k]):
            if _spread(prev[-k:]).max() > webtoon.STRIP_QUIET:
                return k
    return 0


@contextlib.contextmanager
def _unplanned():
    real = webtoon.STRIP_PLAN_REACH
    webtoon.STRIP_PLAN_REACH = 0.0
    try:
        yield
    finally:
        webtoon.STRIP_PLAN_REACH = real


def _pages_of(blob: bytes):
    z = zipfile.ZipFile(io.BytesIO(blob))
    out = []
    for n in sorted(z.namelist()):
        if n.lower().endswith(_PAGE_SUFFIXES):
            im = pyvips.Image.new_from_buffer(z.read(n), '')
            out.append((n, im.width, im.height))
    return out


def _faint_lined(rows: np.ndarray) -> np.ndarray:
    rows = rows.copy()
    rows[:, 400:406] -= 30
    rows[:, 900:906] -= 30
    return np.clip(rows, 0, 255).astype(np.uint8)


def _panel_strip(*segments, width=1272, seed=7):
    rng = np.random.default_rng(seed)
    parts = []
    for kind, n in segments:
        if kind == 'art':
            parts.append(rng.integers(0, 256, (n, width, 3), dtype=np.uint8))
        elif kind == 'white':
            parts.append(np.full((n, width, 3), 255, np.uint8))
        elif kind == 'grey':
            parts.append(np.full((n, width, 3), 154, np.uint8))
        elif kind == 'black':
            parts.append(np.full((n, width, 3), 8, np.uint8))
        elif kind in ('smooth', 'soft'):
            yy, xx = np.mgrid[0:n, 0:width]
            wave = 127.5 + 127.5 * np.sin(2 * np.pi * xx / 400 + yy / 50)
            if kind == 'soft':
                wave = wave + rng.integers(-20, 21, wave.shape)
            parts.append(np.repeat(np.clip(wave, 0, 255).astype(np.uint8)[..., None], 3, axis=2))
        elif kind in ('text', 'sparse'):
            b = np.full((n, width, 3), 255, np.uint8)
            for x in range(200, width - 200, 14 if kind == 'text' else 40):
                b[:, x : x + 4] = 0
            parts.append(b)
        elif kind == 'bubble':
            b = np.full((n, width, 3), 255, np.uint8)
            b[:, 387:391] = 20
            b[:, 1203:1208] = 20
            parts.append(b)
    return np.concatenate(parts)


def _seam(block: np.ndarray, limit: int) -> int:
    at = webtoon._gutter_seam(webtoon._lohi(block), limit)
    return webtoon._least_busy(block, limit) if at is None else at


def check_seam_defects() -> None:
    p = _strip_profile()
    L = round(p.width * p.aspect)

    row = _panel_strip(('bubble', 1))
    check(
        'the test bubble reproduces the trap: invisible to every-8th-column sampling',
        int(row[:, ::8].max()) - int(row[:, ::8].min()) == 0,
    )
    check(
        'but its outline is seen at full resolution, so it is not quiet',
        int(_spread(row)[0]) > webtoon.STRIP_QUIET and not any(m[0] for m in webtoon._classes(webtoon._lohi(row))[1:]),
        f'spread {int(_spread(row)[0])}',
    )
    first, bub, mid, gap = round(0.60 * L), round(0.03 * L), round(0.42 * L), round(0.10 * L)
    blk = _panel_strip(('art', first), ('bubble', bub), ('art', mid), ('white', gap), ('art', L))
    at = _seam(blk, L)
    check(
        'a page is not cut through a bubble whose outline falls between samples',
        at == first + bub + mid,
        f'cut at {at}, bubble {first}..{first + bub}, gutter from {first + bub + mid}',
    )

    minrun = max(1, round(L * webtoon.STRIP_GUTTER_MIN))
    short = 8
    check('an eight-row gap between lines is under the gutter minimum', short < minrun, f'minimum {minrun}')
    blk = _panel_strip(
        ('art', round(0.80 * L)), ('white', short), ('art', round(0.25 * L) - short), ('white', gap), ('art', L)
    )
    at = _seam(blk, L)
    check(
        'a blank run too short to be a gutter - a gap between lines of text - is not cut in',
        at == round(0.80 * L) + round(0.25 * L),
        f'cut at {at}, short run of {short} at {round(0.80 * L)}, minimum {minrun}',
    )

    lo = int(L * webtoon.STRIP_GUTTER_FLOOR)
    blk = _panel_strip(('art', lo - 150), ('white', 150 + short), ('art', 2 * L))
    at = _seam(blk, L)
    check(
        'a gutter reaching only a few rows into the window is measured whole',
        at == lo + short - 1,
        f'cut at {at}, gutter {lo - 150}..{lo + short}, window from {lo}',
    )

    edge = round(1.05 * L)
    blk = _panel_strip(('art', edge), ('grey', 1), ('white', round(0.40 * L)), ('art', L))
    at = _seam(blk, L)
    check(
        'a gutter that opens on a flat grey line is entered past the line',
        at == edge + 1,
        f'cut at {at}, grey line at {edge}, white from {edge + 1}',
    )
    blk = _panel_strip(('art', edge), ('grey', round(0.20 * L)), ('art', round(0.20 * L)), ('white', gap), ('art', L))
    check(
        'and a flat run with no blank page in it is still entered at its top',
        _seam(blk, L) == edge,
        f'cut at {_seam(blk, L)}, grey run from {edge}',
    )

    wide = round(0.40 * L)
    blk = _panel_strip(('art', edge), ('black', 4), ('grey', 2), ('white', wide), ('art', L))
    at = _seam(blk, L)
    check(
        'a gutter past the fold is entered below the border of the panel above, so the panel keeps it',
        at == edge + 6,
        f'cut at {at}, border {edge}..{edge + 6}, white from {edge + 6}',
    )
    blk = _panel_strip(('art', edge), ('black', 4), ('white', wide), ('art', L))
    at = _seam(blk, L)
    check(
        'even when the border runs straight into white gutter',
        at == edge + 4,
        f'cut at {at}, border {edge}..{edge + 4}, white from {edge + 4}',
    )

    top = round(0.60 * L)
    blk = _panel_strip(('art', top), ('white', gap), ('grey', 1), ('black', 4), ('grey', 2), ('art', 2 * L))
    at = _seam(blk, L)
    check(
        'a page ends in its gutter, not past the border of the panel below, so that panel keeps it',
        at == top + gap - 1,
        f'cut at {at}, white {top}..{top + gap}, border from {top + gap}',
    )
    blk = _panel_strip(('art', top), ('white', gap), ('black', 4), ('art', 2 * L))
    at = _seam(blk, L)
    check(
        'even when that border is drawn straight onto the white',
        at == top + gap - 1,
        f'cut at {at}, white {top}..{top + gap}, border from {top + gap}',
    )
    blk = _panel_strip(('art', top), ('grey', gap), ('art', 2 * L))
    at = _seam(blk, L)
    check(
        'a flat grey run with no gutter in it is still cut at its far side',
        at == top + gap - 1,
        f'cut at {at}, grey {top}..{top + gap}',
    )
    floor = int(L * webtoon.STRIP_MIN_FILL)
    text_top = round(0.873 * L)
    text_bottom = text_top + 5 * 20 + 4 * 10
    lines = [('text', 20), ('white', 10)] * 4 + [('text', 20)]
    blk = _panel_strip(('smooth', text_top), *lines, ('smooth', 2 * L))
    s = blk.astype(np.int16)
    window = (s.max(axis=(1, 2)) - s.min(axis=(1, 2)))[floor:L]
    old = floor + len(window) - 1 - int(np.argmin(window[::-1]))
    check(
        'premise: with no gutter in reach, the least-spread row sits between two lines of text',
        text_top <= old < text_bottom,
        f'least spread at {old}, text {text_top}..{text_bottom}',
    )
    at = _seam(blk, L)
    check(
        'with no gutter in reach, a page is cut neither through lettering nor between its lines',
        not text_top <= at < text_bottom,
        f'cut at {at}, text {text_top}..{text_bottom}',
    )
    sparse = [('sparse', 20), ('white', 10)] * 4 + [('sparse', 20)]
    blk = _panel_strip(('soft', text_top), *sparse, ('soft', 2 * L))
    detail = np.abs(np.diff(blk[:, :, 0].astype(np.int16), axis=1)).mean(axis=1)
    check(
        'premise: the sparse lettering carries less fine detail than the texture round it',
        detail[text_top:text_bottom].mean() < detail[floor:text_top].mean(),
        f'{detail[text_top:text_bottom].mean():.1f} in the text, {detail[floor:text_top].mean():.1f} in the texture',
    )
    at = _seam(blk, L)
    check(
        'it is lettering that is stepped round, not fine detail: sparse text beside busy texture',
        not text_top <= at < text_bottom,
        f'cut at {at}, text {text_top}..{text_bottom}',
    )
    smooth_to = round(0.92 * L)
    blk = _panel_strip(('smooth', smooth_to), ('soft', 2 * L))
    at = _seam(blk, L)
    check(
        'and with no lettering in reach either, it goes where there is least fine detail',
        floor <= at < smooth_to,
        f'cut at {at}, smooth rows {floor}..{smooth_to} of the window',
    )

    head = round(0.25 * L)
    blk = _panel_strip(('art', head), ('white', gap), ('grey', 2 * L))
    at = _seam(blk, L)
    check(
        'a gutter at the head of a long flat run, above the window, does not drag the cut up out of it',
        head + gap < lo and at == L - 1,
        f'cut at {at}, white {head}..{head + gap}, window from {lo}',
    )


def check_search_templates() -> None:
    for template, term, want in (
        ('/search{?query}{&page,limit}', 'bat man', '/search?query=bat%20man'),
        ('/search{?page,query}', 'batman', '/search?query=batman'),
        ('/s?q={searchTerms}&start={startPage?}&n={count?}', 'batman', '/s?q=batman&start=&n='),
        ('/s?q={searchTerms?}', 'x', '/s?q=x'),
        ('/opds/v1.2/search?query={searchTerms}', 'one piece', '/opds/v1.2/search?query=one%20piece'),
    ):
        got = rewrite.fill_search(template, term)
        check(f'{template} is filled as {want}', got == want, got)

    check('an optional searchTerms still marks a search', rewrite.is_search_template('/s?q={searchTerms?}'))
    check('a paging template is not a search', not rewrite.is_search_template('/opds/v2/series{?page}'))

    ctx = rewrite.Ctx(
        profile='kobo-clara-hd-2e-bw', public_base='http://proxy.test', base_url='http://127.0.0.1:8899/opds/v2/catalog'
    )
    doc = {
        'links': [{'rel': 'next', 'href': '/opds/v2/series{?page}', 'type': 'application/opds+json', 'templated': True}]
    }
    link = json.loads(rewrite.rewrite(json.dumps(doc).encode(), ctx, None))['links'][0]
    check(
        'a templated paging link routes as a feed, not a search',
        '/kobo-clara-hd-2e-bw/f/' in link['href'],
        link['href'],
    )
    found = re.search(r'/kobo-clara-hd-2e-bw/\w+/([\w-]+)', link['href'])
    target = rewrite.decode_token(found.group(1)) if found else ''
    check(
        'and its template is expanded with nothing, as RFC 6570 does for undefined variables',
        target == 'http://127.0.0.1:8899/opds/v2/series',
        target,
    )
    check('so it is no longer advertised as templated', 'templated' not in link, f'{link}')


def check_rounding() -> None:
    clara = profiles.PROFILES['kobo-clara-hd-2e-bw']
    plain = dataclasses.replace(
        clara,
        fmt='png8',
        black=0,
        white=255,
        gamma=1.12,
        usm_amount=0.0,
        autocrop=False,
        strip_folio=False,
        descreen='none',
    )
    level = 100
    exact = 255.0 * (level / 255.0) ** (1.0 / plain.gamma)
    check('premise: the tone curve lands this level past the half', exact - int(exact) >= 0.5, f'{exact:.3f}')
    flat = np.full((plain.height, plain.width), level, np.uint8)
    blob = pyvips.Image.new_from_memory(flat.tobytes(), plain.width, plain.height, 1, 'uchar').pngsave_buffer()
    out = pyvips.Image.new_from_buffer(pipeline.render_page(blob, plain)[0], '')
    got = np.unique(np.ndarray(buffer=out.write_to_memory(), dtype=np.uint8, shape=(out.height, out.width)))
    check(
        'a mono page is rounded to 8 bits, not truncated',
        got.tolist() == [round(exact)],
        f'{got.tolist()} for {exact:.3f}',
    )

    yy, xx = np.mgrid[0:1200, 0:900]
    grain = np.random.default_rng(4).uniform(-15, 15, (1200, 900))
    tone = np.where((yy // 2 + xx // 2) % 2 == 0, 90.0, 170.0) + grain
    bands = [tone, tone * 0.8 + 20, tone * 0.6 + 50]
    grey = pyvips.Image.new_from_memory(np.clip(tone, 0, 255).astype(np.uint8).tobytes(), 900, 1200, 1, 'uchar')
    colour = pyvips.Image.new_from_memory(
        np.dstack([np.clip(b, 0, 255).astype(np.uint8) for b in bands]).tobytes(), 900, 1200, 3, 'uchar'
    )
    for label, im in (('grey', grey), ('colour', colour)):
        cleaned = pipeline.descreen(im, clara, 0.3)
        before = np.ndarray(buffer=im.write_to_memory(), dtype=np.uint8, shape=(1200, 900, im.bands)).astype(float)
        after = np.ndarray(buffer=cleaned.write_to_memory(), dtype=np.uint8, shape=(1200, 900, im.bands)).astype(float)
        check(
            f'premise: descreen notches the {label} screentone',
            after.std() < before.std() - 5,
            f'{before.std():.1f} -> {after.std():.1f}',
        )
        drift = float(np.abs(after.mean(axis=(0, 1)) - before.mean(axis=(0, 1))).max())
        check(f'descreen keeps the {label} page at its own mean level', drift < 0.25, f'drift {drift:.3f}')

    inked = tone.copy()
    inked[:200] = 255.0
    inked[500:560, 100:800] = 0.0
    inked[800:1000, 300:340] = 255.0
    stacks = [inked, inked * 0.8 + 20, inked * 0.6 + 50]
    grey = pyvips.Image.new_from_memory(np.clip(inked, 0, 255).astype(np.uint8).tobytes(), 900, 1200, 1, 'uchar')
    colour = pyvips.Image.new_from_memory(
        np.dstack([np.clip(b, 0, 255).astype(np.uint8) for b in stacks]).tobytes(), 900, 1200, 3, 'uchar'
    )
    wide = dataclasses.replace(clara, descreen_deadband=2.0)
    floor = max(wide.descreen_min_freq, 0.3 / 2.0)
    for label, im in (('grey', grey), ('colour', colour)):
        luma = im if im.bands == 1 else im.colourspace('b-w')
        plane = np.ndarray(buffer=luma.write_to_memory(), dtype=np.uint8, shape=(1200, 900)).astype(np.float32)
        notched = pipeline._descreen_plane(plane.copy(), floor, wide)
        whole = notched is not None and notched.shape == plane.shape
        check(
            f'premise: the notch filters the {label} page and returns it at its own size',
            whole,
            f'{None if notched is None else notched.shape} for {plane.shape}',
        )
        if not whole:
            continue
        kept = np.where(np.abs(notched - plane) < wide.descreen_deadband, plane, notched)
        source = np.ndarray(buffer=im.write_to_memory(), dtype=np.uint8, shape=(1200, 900, im.bands)).astype(np.float32)

        def rounded(values: np.ndarray, source=source, plane=plane) -> np.ndarray:
            shifted = values[:, :, None] if source.shape[2] == 1 else source + (values - plane)[:, :, None]
            return np.clip(np.rint(shifted), 0, 255).astype(np.uint8)

        want = rounded(kept)
        out = pipeline.descreen(im, wide, 0.3)
        got = np.ndarray(buffer=out.write_to_memory(), dtype=np.uint8, shape=(1200, 900, im.bands))
        unclipped = notched[:, :, None] if im.bands == 1 else source + (notched - plane)[:, :, None]
        check(
            f'premise: on the {label} page the deadband keeps pixels and the notch rings past black and white',
            (rounded(notched) != want).any() and unclipped.max() > 255.5 and unclipped.min() < -0.5,
            f'deadband decides {int((rounded(notched) != want).sum())} values, '
            f'unclipped range {unclipped.min():.1f}..{unclipped.max():.1f}',
        )
        check(
            f'descreen of the {label} page is the notch, less changes under the deadband, rounded and clipped',
            np.array_equal(got, want),
            f'{int((got != want).sum())} values differ, largest by {int(np.abs(got.astype(int) - want).max())}',
        )

    half = dataclasses.replace(clara, descreen_deadband=0.5)
    plane = np.ndarray(buffer=grey.write_to_memory(), dtype=np.uint8, shape=(1200, 900)).astype(np.float32)
    notched = pipeline._descreen_plane(plane.copy(), floor, half)
    if notched is not None and notched.shape == plane.shape:
        want = np.clip(np.rint(np.where(np.abs(notched - plane) < 0.5, plane, notched)), 0, 255).astype(np.uint8)
        got = pipeline._to_numpy(pipeline.descreen(grey, half, 0.3))
        same, detail = np.array_equal(got, want), f'{int((got != want).sum())} values differ'
    else:
        same, detail = False, f'the notch returned {None if notched is None else notched.shape}'
    check('a grey page at a half-level deadband comes out exactly as the deadband would leave it', same, detail)
    steps = {}
    real_copyto = np.copyto
    for band in (0.5, 2.0):
        seen = []

        def counting(*args, seen=seen, **kwargs):
            seen.append(1)
            return real_copyto(*args, **kwargs)

        with mock.patch.object(pipeline.np, 'copyto', counting):
            pipeline.descreen(grey, dataclasses.replace(clara, descreen_deadband=band), 0.3)
        steps[band] = len(seen)
    check(
        'a grey page skips the deadband step where rounding already does its work, and only there',
        steps == {0.5: 0, 2.0: 1},
        f'deadband steps run: {steps}',
    )


def check_bit_depth() -> None:
    mono = profiles.PROFILES['kobo-clara-hd-2e-bw']
    colour = dataclasses.replace(profiles.PROFILES['kindle-colorsoft-1-2'], auto_mono=False)
    strip = _strip_profile()

    def twins(bands: int) -> tuple[bytes, bytes]:
        a = np.full((1400, 900, bands), 255, np.uint8)
        art = min(bands, 3)
        a[200:1200, 150:450, :art] = (200, 40, 40)[:art]
        a[200:1200, 450:750, :art] = (40, 60, 190)[:art]
        a[600:700, 150:750, :art] = 20
        if bands in (2, 4):
            a[..., -1] = 0
            a[200:1200, 150:750, -1] = 255
        deep = a.astype(np.uint16) * 257
        eight = pyvips.Image.new_from_memory(a.tobytes(), 900, 1400, bands, 'uchar')
        sixteen = pyvips.Image.new_from_memory(deep.tobytes(), 900, 1400, bands, 'ushort')
        sixteen = sixteen.copy(interpretation='grey16' if bands < 3 else 'rgb16')
        return eight.pngsave_buffer(), sixteen.pngsave_buffer()

    def pixels(blob: bytes) -> np.ndarray:
        im = pyvips.Image.new_from_buffer(blob, '')
        return np.ndarray(buffer=im.write_to_memory(), dtype=np.uint8, shape=(im.height, im.width, im.bands))

    for bands, kind in ((1, 'grey'), (2, 'grey and alpha'), (3, 'RGB'), (4, 'RGBA')):
        eight, sixteen = twins(bands)
        loaded = pyvips.Image.new_from_buffer(sixteen, '')
        check(f'premise: the 16-bit {kind} fixture loads as 16-bit', loaded.format == 'ushort', loaded.format)
        for prof in (mono, colour):
            a, b = pixels(pipeline.render_page(eight, prof)[0]), pixels(pipeline.render_page(sixteen, prof)[0])
            check(
                f'a 16-bit {kind} page renders exactly like its 8-bit twin ({prof.name})',
                a.shape == b.shape and np.array_equal(a, b),
                f'{int(np.abs(a.astype(int) - b.astype(int)).max()) if a.shape == b.shape else (a.shape, b.shape)}',
            )
        if bands != 2:
            a, b = webtoon._strip_rows(eight, strip), webtoon._strip_rows(sixteen, strip)
            check(
                f'the strip reader reads a 16-bit {kind} slice like its 8-bit twin',
                a is not None and b is not None and np.array_equal(a, b),
            )

    def every_level(bands: int) -> np.ndarray:
        x = np.arange(768) // 3
        a = np.empty((64, 768, bands), np.uint8)
        for c in range(bands):
            alpha = bands in (2, 4) and c == bands - 1
            a[:, :, c] = 255 - x if alpha else (x + 85 * c) % 256
        return a

    def linear(a: np.ndarray, bands: int) -> np.ndarray:
        v = a.astype(np.float64) / 255.0
        out = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
        if bands in (2, 4):
            out[..., -1] = v[..., -1]
        return out.astype(np.float32)

    for bands, kind in ((1, 'grey'), (2, 'grey and alpha'), (3, 'RGB'), (4, 'RGBA')):
        a = every_level(bands)
        for label, data, fmt, slack in (
            ('float page in 0-255', a.astype(np.float32), 'float', 0),
            ('float page in 0-1, linear light', linear(a, bands), 'float', 1),
            ('signed 16-bit page', np.rint(a * (32767 / 255)).astype(np.int16), 'short', 0),
            ('signed 8-bit page', np.rint(a * (127 / 255)).astype(np.int8), 'char', 1),
            ('32-bit page', a.astype(np.uint32) * 16843009, 'uint', 0),
        ):
            blob = pyvips.Image.new_from_memory(data.tobytes(), 768, 64, bands, fmt).tiffsave_buffer()
            loaded = pipeline._open(blob)
            got = (
                np.ndarray(buffer=loaded.write_to_memory(), dtype=np.uint8, shape=(64, 768, loaded.bands))
                if loaded.format == 'uchar' and loaded.bands == bands
                else None
            )
            off = None if got is None else int(np.abs(got.astype(int) - a.astype(int)).max())
            check(
                f'a {label} ({kind}) decodes as its 8-bit twin',
                off is not None and off <= slack,
                f'{loaded.format}, {loaded.bands} band(s)' if got is None else f'off by up to {off}',
            )

    halves = np.zeros((1400, 900, 3), np.uint8)
    halves[:, :450] = (200, 30, 30)
    halves[:, 450:] = (30, 30, 200)
    cmyk = pyvips.Image.new_from_memory(halves.tobytes(), 900, 1400, 3, 'uchar').colourspace('cmyk').jpegsave_buffer()
    check('premise: the CMYK fixture loads as CMYK', pyvips.Image.new_from_buffer(cmyk, '').interpretation == 'cmyk')
    rows = webtoon._strip_rows(cmyk, strip)
    mid = None if rows is None else len(rows) // 2
    left = [] if rows is None else rows[mid, 100].tolist()
    right = [] if rows is None else rows[mid, -100].tolist()
    check(
        'the strip reader reads a CMYK slice as the colours it shows',
        bool(left) and left[0] > max(left[1:]) + 80 and right[2] > max(right[:2]) + 50,
        f'left {left} should be red, right {right} blue',
    )


def check_lazy_decode() -> None:
    bad = half_decodable()
    try:
        pyvips.Image.new_from_buffer(bad, '')
        opens = True
    except pyvips.Error:
        opens = False
    check('premise: the broken page opens, and fails only once it is decoded', opens)

    for name in ('kobo-clara-hd-2e-bw', 'kindle-colorsoft-1-2'):
        try:
            pipeline.render_page(bad, profiles.PROFILES[name])
            got = 'rendered'
        except pipeline.UnreadableImage:
            got = 'UnreadableImage'
        except Exception as exc:
            got = type(exc).__name__
        check(f'a page that fails mid-decode raises UnreadableImage ({name})', got == 'UnreadableImage', got)

    try:
        got = str(pipeline.same_picture(bad, fake_page(0)))
    except Exception as exc:
        got = type(exc).__name__
    check('same_picture calls a page that fails mid-decode different, rather than raising', got == 'False', got)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for i in range(3):
            z.writestr(f'{i:03d}.jpg', fake_page(i, 800, 1500))
        z.writestr('003.gif', bad)
        for i in range(4, 7):
            z.writestr(f'{i:03d}.jpg', fake_page(i, 800, 1500))
    strip = _strip_profile()
    try:
        out = zipfile.ZipFile(io.BytesIO(b''.join(cbz.repack_iter(io.BytesIO(buf.getvalue()), strip, 1))))
        pages = [n for n in out.namelist() if n.lower().endswith(_PAGE_SUFFIXES)]
        got = f'{len(pages)} pages' if out.testzip() is None else 'corrupt archive'
    except Exception as exc:
        pages, got = [], f'{type(exc).__name__}: {str(exc)[:40]}'
    check('a webtoon download survives a slice that fails mid-decode', len(pages) > 0, got)


def check_reslice_edges() -> None:
    import warnings

    import itertools

    strip = _strip_profile()

    def png(a: np.ndarray) -> bytes:
        bands = 1 if a.ndim == 2 else a.shape[2]
        return pyvips.Image.new_from_memory(a.tobytes(), a.shape[1], a.shape[0], bands, 'uchar').pngsave_buffer()

    def archive(entries) -> bytes:
        buf = io.BytesIO()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with zipfile.ZipFile(buf, 'w') as z:
                for name, blob in entries:
                    z.writestr(name, blob)
        return buf.getvalue()

    rng = np.random.default_rng(5)
    tall = archive([('001.png', png(rng.integers(0, 256, (12800, 800, 3), dtype=np.uint8)))])
    scanned = [0]
    real_lohi = webtoon._lohi

    def counting(rows):
        scanned[0] += len(rows)
        return real_lohi(rows)

    webtoon._lohi = counting
    try:
        tiles = [t[3] for t in _tiles(tall, strip)]
    finally:
        webtoon._lohi = real_lohi
    total = sum(len(t) for t in tiles)
    decoded = len(webtoon._strip_rows(zipfile.ZipFile(io.BytesIO(tall)).read('001.png'), strip))
    check('premise: one slice twelve screens tall is cut into many pages', len(tiles) >= 10, f'{len(tiles)} pages')
    check('no page keeps the whole slice alive', all(t.base is None for t in tiles))
    check(
        'every row of a tall slice is read once, however many pages and repeats it makes',
        scanned[0] == decoded,
        f'{scanned[0]} rows read of {decoded}, cut into {total}',
    )

    rows = webtoon._strip_rows(png(np.full((1000, 20, 3), 90, np.uint8)), strip)
    check(
        'a sliver of an entry is not blown up past the upscale ceiling',
        rows is not None and rows.shape[1] == strip.width and len(rows) <= 8000,
        f'{None if rows is None else rows.shape}',
    )

    def margined(h: int, i: int) -> np.ndarray:
        a = np.full((h, 800, 3), 255, np.uint8)
        a[:, 120:680] = rng.integers(0, 256, (h, 560, 3), dtype=np.uint8)
        a[:, 120:680, 0] = 40 + i
        return a

    mono = dataclasses.replace(profiles.PROFILES['kindle-pw-6-7'], reslice=True)
    src = archive([(f'{i:03d}.png', png(margined(h, i))) for i, h in enumerate((1300, 1100, 100))])
    cut = [len(t[3]) for t in _tiles(src, mono)]
    screen = round(mono.width * mono.aspect)
    want = [(mono.width, screen, min(h, screen)) for h in cut]
    got = []
    out = zipfile.ZipFile(io.BytesIO(b''.join(cbz.repack_iter(io.BytesIO(src), mono, 1))))
    for n in sorted(out.namelist()):
        if n.endswith(_PAGE_SUFFIXES):
            im = pyvips.Image.new_from_buffer(out.read(n), '')
            a = np.ndarray(buffer=im.write_to_memory(), dtype=np.uint8, shape=(im.height, im.width, im.bands))
            inked = int((a.max(axis=(1, 2)) != a.min(axis=(1, 2))).sum())
            got.append((im.width, im.height, inked))
    check('premise: the strip ends on a page wider than it is tall', bool(cut) and cut[-1] < mono.width, f'{cut}')
    check(
        'a re-cut page is never rotated or cropped, whatever the profile asks of a paged book',
        got == want,
        f'got {got} (width, height, rows with ink), wanted {want}',
    )

    dup = archive([('001.png', png(np.full((1400, 900), level, np.uint8))) for level in (60, 200)])
    dup = archive(
        [(i.filename, zipfile.ZipFile(io.BytesIO(dup)).read(i)) for i in zipfile.ZipFile(io.BytesIO(dup)).infolist()]
        + [('002.png', png(np.full((1400, 900), 128, np.uint8)))]
    )
    out = zipfile.ZipFile(
        io.BytesIO(b''.join(cbz.repack_iter(io.BytesIO(dup), profiles.PROFILES['kobo-clara-hd-2e-bw'], 1)))
    )
    means = []
    for n in sorted(out.namelist()):
        if n.endswith(_PAGE_SUFFIXES):
            im = pyvips.Image.new_from_buffer(out.read(n), '')
            means.append(round(im.avg()))
    check(
        'two entries sharing a name both come out, each as itself',
        len(means) == 3 and len(set(means)) == 3,
        f'{means}',
    )

    try:
        got = sorted(['10.jpg', '9.jpg', '1\u00b22.jpg'], key=cbz.natural_key)
    except Exception as exc:
        got = type(exc).__name__
    check(
        'a name with a superscript digit sorts instead of failing the download',
        isinstance(got, list) and got.index('9.jpg') < got.index('10.jpg'),
        ascii(got),
    )

    calls = []
    src = _strip_cbz([1280, 1000, 1000, 1280, 640, 1000])
    out = zipfile.ZipFile(
        io.BytesIO(b''.join(cbz.repack_iter(io.BytesIO(src), strip, 1, progress=lambda d, t: calls.append((d, t)))))
    )
    pages = [n for n in out.namelist() if n.endswith(_PAGE_SUFFIXES)]
    check(
        'webtoon progress moves once per page written',
        len(calls) == len(pages) + 2,
        f'{len(calls)} reports for {len(pages)} pages',
    )
    check(
        'never goes backwards, and reaches the whole only when the strip is done',
        all(a[0] <= b[0] for a, b in itertools.pairwise(calls))
        and calls[-1][0] == calls[-1][1]
        and all(d < t for d, t in calls[:-1]),
        f'{calls}',
    )


def _text(text: str, dpi: int = 300, bold: bool = False) -> pyvips.Image:
    from PIL import Image, ImageDraw, ImageFont

    size = round(12 * dpi / 72)
    font = ImageFont.load_default(size=size)
    stroke = round(size / 40) if bold else 0
    left, top, right, bottom = font.getbbox(text, stroke_width=stroke)
    canvas = Image.new('L', (right - left, bottom - top), 0)
    ImageDraw.Draw(canvas).text((-left, -top), text, fill=255, font=font, stroke_width=stroke, stroke_fill=255)
    return pyvips.Image.new_from_memory(canvas.tobytes(), canvas.width, canvas.height, 1, 'uchar')


def _lettering(text: str, width: int = 1272, x: int | None = None) -> np.ndarray:
    t = _text(text, bold=True)
    ink = np.ndarray(buffer=t.cast('uchar').write_to_memory(), dtype=np.uint8, shape=(t.height, t.width)) > 128
    used = np.flatnonzero(ink.any(axis=1))
    ink = ink[used[0] : used[-1] + 1]
    rows = np.full((len(ink), width, 3), 255, np.uint8)
    x = (width - ink.shape[1]) // 2 if x is None else x
    rows[:, x : x + ink.shape[1]][ink] = 0
    return rows


def check_strip_lettering() -> None:
    p = _strip_profile()
    L = p.height
    reader = folio._reader()
    check('premise: the text detector is there to ask', reader is not None)

    def bubble(gap: int, first: str | None = 'I NEEDED', first_x=None, second_x=None, lead=0, over=0, under=0):
        above = _lettering(first, x=first_x) if first else _panel_strip(('smooth', 60))
        parts = [
            _panel_strip(('smooth', lead or round(1.05 * L))),
            _panel_strip(('white', 8)),
            above,
            _panel_strip(('smooth', over)),
            _panel_strip(('white', gap)),
            _panel_strip(('smooth', under), seed=9),
            _lettering('TO BE AN EXAMPLE', x=second_x),
            _panel_strip(('white', 200)),
            _panel_strip(('smooth', L), seed=8),
        ]
        g0 = sum(len(x) for x in parts[:4])
        return np.concatenate(parts), g0, g0 + gap, g0 + gap + under + len(parts[6])

    asked = []

    def spy(img, *args, **kw):
        asked.append((args, kw))
        return reader(img, *args, **kw)

    block, g0, g1, l2 = bubble(26)
    lohi = webtoon._lohi(block)
    blind = webtoon._gutter_seam(lohi, L)
    check(
        'premise: past the fold, the first gutter the seam finds is the gap between two lines of one bubble',
        L < g0 and g0 <= (blind or 0) < g1,
        f'cut at {blind}, gap {g0}..{g1}, fold {L}',
    )
    with mock.patch.object(folio, '_engine', spy):
        got = webtoon._gutter_seam(lohi, L, block)
        check(
            'shown the rows, it reads the lettering and cuts after the second line instead',
            got == l2,
            f'cut at {got}, second line ends at {l2}',
        )
        check(
            'and asks the detector for boxes alone, with no argument that would retune it for the folio pass',
            asked and all(a == () and k == {'use_det': True, 'use_cls': False, 'use_rec': False} for a, k in asked),
            f'{asked}',
        )
        wide, w0, w1, _ = bubble(60)
        before = len(asked)
        got = webtoon._gutter_seam(webtoon._lohi(wide), L, wide)
        check(
            'a gap between lines as tall as a gutter can be is a gutter, and the detector is not asked',
            w0 <= (got or 0) < w1 and len(asked) == before,
            f'cut at {got}, gap {w0}..{w1}, asked {len(asked) - before}',
        )
        lines = [_lettering(t) for t in ('I KNEW', 'IT WOULD', 'WORK OUT')]
        three = np.concatenate(
            [
                _panel_strip(('smooth', round(1.05 * L))),
                _panel_strip(('white', 8)),
                lines[0],
                _panel_strip(('white', 26)),
                lines[1],
                _panel_strip(('white', 60)),
                lines[2],
                _panel_strip(('white', 200)),
                _panel_strip(('smooth', L), seed=8),
            ]
        )
        t0 = round(1.05 * L) + 8 + len(lines[0])
        t1 = t0 + 26 + len(lines[1])
        t2 = t1 + 60 + len(lines[2])
        blind = webtoon._gutter_seam(webtoon._lohi(three), L)
        got = webtoon._gutter_seam(webtoon._lohi(three), L, three)
        check(
            'premise: a bubble of three lines, the first gap short and the second as tall as a gutter can be',
            t0 <= (blind or 0) < t0 + 26,
            f'cut at {blind}, gaps {t0}..{t0 + 26} and {t1}..{t1 + 60}',
        )
        check(
            'once one gap proves to lie between lines, the next is read whatever its height: the bubble stays whole',
            got == t2,
            f'cut at {got}, last line ends at {t2}',
        )
        lone, o0, o1, _ = bubble(26, first=None)
        before = len(asked)
        got = webtoon._gutter_seam(webtoon._lohi(lone), L, lone)
        check(
            'a short gap with lettering below it and artwork above is a gutter',
            o0 <= (got or 0) < o1 and len(asked) > before,
            f'cut at {got}, gap {o0}..{o1}, asked {len(asked) - before}',
        )
        for side_, kw in (('above', {'over': 50}), ('below', {'under': 50})):
            apart, a0, a1, _ = bubble(26, **kw)
            before = len(asked)
            got = webtoon._gutter_seam(webtoon._lohi(apart), L, apart)
            check(
                f'lettering 50 rows {side_} a short gap, beyond artwork, is another bubble, and the gap is a gutter',
                a0 <= (got or 0) < a1 and len(asked) > before,
                f'cut at {got}, gap {a0}..{a1}, asked {len(asked) - before}',
            )
        far, f0, f1, _ = bubble(26, lead=round(2.0 * L) - 20 - 8 - len(_lettering('I NEEDED')))
        before = len(asked)
        got = webtoon._gutter_seam(webtoon._lohi(far), L, far)
        check(
            'a gap running on past the end of the search window may be a gutter too long to see, and is taken',
            f0 < round(2.0 * L) < f1 and f0 <= (got or 0) < f1 and len(asked) == before,
            f'cut at {got}, gap {f0}..{f1}, window ends {round(2.0 * L)}, asked {len(asked) - before}',
        )
    side, s0, s1, _ = bubble(26, first_x=40, second_x=620)
    found, _ = reader(side[s0 - 300 : s1 + 300].copy(), use_det=True, use_cls=False, use_rec=False)
    ys = [(min(q[1] for q in b) + s0 - 300, max(q[1] for q in b) + s0 - 300) for b in found or []]
    check(
        'premise: the detector finds a line above that gap and one below it',
        any(b < s0 + 4 for _, b in ys) and any(t > s1 - 4 for t, _ in ys),
        f'{ys}, gap {s0}..{s1}',
    )
    got = webtoon._gutter_seam(webtoon._lohi(side), L, side)
    check(
        'but a line to the left above a line to the right is two bubbles, and the gap between them is a gutter',
        s0 <= (got or 0) < s1,
        f'cut at {got}, gap {s0}..{s1}',
    )

    def broken(*_a, **_k):
        raise RuntimeError('the model is gone')

    with mock.patch.object(folio, '_engine', broken):
        got = webtoon._gutter_seam(lohi, L, block)
    check('a detector that fails leaves the gap a gutter, as before', g0 <= (got or 0) < g1, f'cut at {got}')
    with mock.patch.object(folio, '_engine', None), mock.patch.object(folio, '_engine_failed', True):
        got = webtoon._gutter_seam(lohi, L, block)
    check('and so does a reader that could not start', g0 <= (got or 0) < g1, f'cut at {got}')

    def first_page(q, *slices) -> int:
        return len(next(_tiles(_archive_of(*slices), q))[3])

    on = first_page(p, block)
    try:
        profiles.use_folio(False)
        off = first_page(_strip_profile(), block)
    finally:
        profiles.use_folio(True)
    check('a download keeps both lines of the bubble on one page', on == l2, f'first page {on} rows, lines end {l2}')
    check(
        'and with OCR turned off, the cut is where it always was',
        g0 <= off < g1,
        f'first page {off} rows, gap {g0}..{g1}',
    )
    window = round(2.0 * L)
    edge, e0, e1, _ = bubble(26, lead=window - 8 - 26 - 8 - len(_lettering('I NEEDED')))
    whole, split = first_page(p, edge), first_page(p, edge[: window + 1], edge[window + 1 :])
    check(
        'premise: a gap ending 8 rows short of the search window, its second line running on past the window',
        e1 == window - 8,
        f'gap {e0}..{e1}, window ends {window}',
    )
    check(
        'the detector sees the line running past the window, so that gap is not taken for a gutter either',
        not e0 <= whole < e1,
        f'first page {whole} rows, gap {e0}..{e1}',
    )
    check(
        'and the rows past the window are always there to show it, so the cut does not hang on how the strip is sliced',
        whole == split,
        f'first page {whole} rows from one slice, {split} from two',
    )


def check_strip_fill() -> None:
    p = _strip_profile()
    L = p.height

    def strip(first, gap, second, after=0.20):
        parts = [
            _panel_strip(('smooth', round(first * L))),
            _panel_strip(('white', round(gap * L))),
            _panel_strip(('smooth', round(second * L)), seed=9),
            _panel_strip(('white', round(after * L))),
            _panel_strip(('smooth', L), seed=8),
        ]
        edges = np.cumsum([len(x) for x in parts])
        return np.concatenate(parts), edges

    def first_page(block, q=p) -> np.ndarray:
        return next(_tiles(_archive_of(block), q))[3]

    block, (a1, g1, b1, g2, _) = strip(0.45, 0.15, 0.48)
    lohi = webtoon._lohi(block)
    before = webtoon._gutter_seam(lohi, L)
    check(
        'premise: artwork to 45% of a screen, a gutter to 60%, and the next artwork ending past the fold, at 108%',
        a1 <= (before or 0) < g1 and L < b1 < g2,
        f'cut at {before}, gutter {a1}..{g1}, next artwork ends {b1}, fold {L}',
    )
    page = first_page(block)
    check(
        'a page that would be over half blank takes the next artwork too, down to the gutter after it',
        len(page) == b1 and np.array_equal(page, block[:b1]),
        f'first page {len(page)} rows, next artwork ends {b1}, gutter before it at {a1}..{g1}',
    )
    far, (fa, f1, fb, _, _) = strip(0.45, 0.15, 0.55)
    got = len(first_page(far))
    check(
        'an artwork ending at 115% of a screen would shrink the page below 90%, so it starts the next page instead',
        fa <= got < f1 and fb > L / 0.9,
        f'first page {got} rows, gutter {fa}..{f1}, next artwork ends {fb}',
    )
    tight, (ta, t1, tb, tg, _) = strip(0.45, 0.15, 0.48, after=0.02)
    got = len(first_page(tight))
    check(
        'the gutter after the next artwork must be as tall as a band, not a gap between two lines of large lettering',
        ta <= got < t1 and tg - tb > round(L * webtoon.STRIP_GUTTER_MIN),
        f'first page {got} rows, gutter {ta}..{t1}, the next artwork is followed by {tg - tb} rows of white',
    )
    parts = [
        _panel_strip(('smooth', round(0.45 * L))),
        _panel_strip(('white', round(0.15 * L))),
        _panel_strip(('smooth', round(0.40 * L)), seed=9),
        _panel_strip(('white', 8)),
        _lettering('THE GREATEST'),
        _panel_strip(('white', 60)),
        _lettering('ESTATE'),
        _panel_strip(('white', 200)),
        _panel_strip(('smooth', L), seed=8),
    ]
    logo = np.concatenate(parts)
    la, lf = (sum(len(x) for x in parts[:k]) for k in (1, 2))
    lg = sum(len(x) for x in parts[:5])
    got = len(first_page(logo))
    try:
        profiles.use_folio(False)
        blind = len(first_page(logo, _strip_profile()))
    finally:
        profiles.use_folio(True)
    check(
        'premise: with OCR off, the page takes the next artwork down to a 60-row gap between two lines of a title',
        blind == lg and 60 > round(L * webtoon.STRIP_BAND_MIN) and L < lg <= L / 0.9,
        f'first page {blind} rows, the gap starts at {lg}',
    )
    check(
        'the detector reads that gap, taller than any the lettering rule reads, and the title stays whole',
        la <= got < lf and 60 > round(L * webtoon.STRIP_LETTERING),
        f'first page {got} rows, gutter {la}..{lf}',
    )
    parts[5] = _panel_strip(('white', round(0.10 * L)))
    apart = np.concatenate(parts)
    asked = []
    reader = folio._reader()

    def spy(img, *args, **kw):
        asked.append(1)
        return reader(img, *args, **kw)

    with mock.patch.object(folio, '_engine', spy):
        got = len(first_page(apart))
    check(
        'but white a tenth of a screen tall is a gutter whatever lies round it: the detector is not asked, '
        'and the page takes the next artwork down to it',
        got == lg and not asked,
        f'first page {got} rows, the gap starts at {lg}, detector asked {len(asked)} times',
    )
    full, (ua, uf, ub, _, _) = strip(0.65, 0.10, 0.28)
    got = len(first_page(full))
    check(
        'a page 35% blank below its artwork is left as it is, though the next artwork would fit at 97%',
        ua <= got < uf and L < ub <= L / 0.9,
        f'first page {got} rows, gutter {ua}..{uf}, next artwork ends {ub}',
    )
    grey = np.concatenate(
        [
            _panel_strip(('smooth', round(0.45 * L))),
            _panel_strip(('grey', round(0.20 * L))),
            _panel_strip(('white', round(0.05 * L))),
            _panel_strip(('smooth', round(0.32 * L)), seed=9),
            _panel_strip(('white', round(0.20 * L))),
            _panel_strip(('smooth', L), seed=8),
        ]
    )
    g_art, g_white, g_next = round(0.65 * L), round(0.70 * L), round(1.02 * L)
    got = len(first_page(grey))
    check(
        'a flat grey panel edge below the artwork is not blank: white from 65% down leaves the page as it is',
        g_art <= got < g_white and L < g_next <= L / 0.9,
        f'first page {got} rows, white {g_art}..{g_white}, next artwork ends {g_next}',
    )
    across = np.concatenate(
        [
            _panel_strip(('smooth', round(0.45 * L))),
            _panel_strip(('white', round(0.62 * L))),
            _panel_strip(('smooth', round(0.02 * L)), seed=9),
            _panel_strip(('white', round(0.20 * L))),
            _panel_strip(('smooth', L), seed=8),
        ]
    )
    plain = webtoon._gutter_seam(webtoon._lohi(across), L)
    got = webtoon._gutter_seam(webtoon._lohi(across), L, None, True)
    check(
        'a gutter running on across the fold is cut where it always was, with nothing after it on the screen',
        got == plain,
        f'cut at {got}, without the rule at {plain}',
    )
    margin = round(L * webtoon.STRIP_TOP_MARGIN)
    fresh = webtoon._cut(block, lohi, L, margin, False)[0]
    resumed = webtoon._cut(block, lohi, L, margin, True)[0]
    check(
        'a page carried on from a cut through artwork ends at its first gutter, as a planned artwork needs it to',
        fresh == b1 and a1 <= resumed < g1,
        f'opening on a gutter {fresh}, carried on {resumed}',
    )


def check_strip_empty() -> None:
    p = _strip_profile()
    L = p.height
    w = 1272
    rng = np.random.default_rng(201)

    def fade(n, top=200, bottom=60):
        return np.repeat(np.linspace(top, bottom, n).round().astype(np.uint8)[:, None, None], w, 1).repeat(3, 2)

    grain = np.clip(150 + rng.integers(-12, 13, (round(1.2 * L), w, 1)), 0, 255).astype(np.uint8).repeat(3, 2)
    marked = fade(round(1.2 * L))
    marked[600:620, 200:400] = 0
    speckled = fade(round(1.2 * L))
    for k in range(6):
        speckled[150 + 120 * k, 300 + 110 * k] = speckled[150 + 120 * k, 300 + 110 * k] - 70
    dots = fade(round(1.2 * L))
    for x in (600, 620, 640):
        dots[800:808, x : x + 8] = 0
    parts = [
        _panel_strip(('smooth', round(0.6 * L))),
        _panel_strip(('white', round(0.1 * L))),
        fade(round(1.5 * L)),
        _panel_strip(('white', round(0.1 * L))),
        _panel_strip(('smooth', round(0.6 * L)), seed=9),
        _panel_strip(('white', round(0.1 * L))),
        grain,
        _panel_strip(('white', round(0.1 * L))),
        marked,
        _panel_strip(('white', round(0.1 * L))),
        speckled,
        _panel_strip(('white', round(0.1 * L))),
        dots,
        _panel_strip(('white', round(0.1 * L))),
        _panel_strip(('smooth', round(0.6 * L)), seed=8),
    ]
    blob = _archive_of(np.concatenate(parts))
    budget = webtoon.STRIP_SPECK * p.width * p.height

    def ink(rows):
        lit = rows[_spread(rows) > webtoon.STRIP_FAINT]
        edge = round(rows.shape[1] * webtoon.STRIP_EDGE)
        y = lit[:, edge : rows.shape[1] - edge].astype(np.float64) @ np.array([0.299, 0.587, 0.114])
        return int((np.abs(y - y.mean(axis=1, keepdims=True)) > webtoon.STRIP_FAINT / 2).sum()) if len(lit) else 0

    def nothing(rows):
        return ink(rows) <= budget

    def pages(source):
        consumed, origins = {}, {}
        got = [t for t in webtoon.strip_tiles(_strip_entries(source), p, consumed, origins) if t[0] == 'tile']
        return got, consumed, origins

    with mock.patch.object(webtoon, '_empty', lambda *_: False):
        before, _, _ = pages(blob)
    after, consumed, origins = pages(blob)
    blank = [t for t in before if nothing(t[3])]
    counts = [ink(t[3]) for t in before]
    check(
        'premise: without the rule, the fade and a flat grain of grey ship as pages with no ink on them, '
        'the grain spreading more than a quiet gutter may',
        len([t for t in blank if _spread(t[3]).max() <= webtoon.STRIP_FAINT]) >= 2
        and any(webtoon.STRIP_QUIET < _spread(t[3]).max() <= webtoon.STRIP_FAINT for t in blank),
        f'{len(blank)} empty pages of {len(before)}, spreading {[int(_spread(t[3]).max()) for t in blank]}',
    )
    check(
        'premise: a fade with six specks of grain carries ink, but less than the threshold, and one with a '
        'lone ellipsis of three dots carries more, but less than four times it',
        any(0 < c <= budget for c in counts) and any(budget < c < 4 * budget for c in counts),
        f'ink per page {counts}, threshold {budget:.0f} pixels',
    )
    same = [(t[3], t[4], t[5]) for t in before if not nothing(t[3])]
    shipped = [ink(t[3]) for t in after]
    check(
        'a page with nothing on it but specks is left out, and every other page ships as it did, '
        'the marked fade and the ellipsis included',
        len(after) == len(before) - len(blank)
        and all(np.array_equal(a[0], b[3]) and a[1:] == (b[4], b[5]) for a, b in zip(same, after, strict=True))
        and not any(nothing(t[3]) for t in after)
        and 3 * 8 * 8 in shipped
        and 6 not in shipped,
        f'{len(before)} pages before, {len(after)} after, ink per page {counts}, shipped {shipped}',
    )
    n = len(after)
    check(
        'the pages left are numbered 1..n, and the maps that report progress and sync it with them',
        [t[1] for t in after] == list(range(1, n + 1))
        and sorted(consumed) == list(range(1, n + 1))
        and sorted(origins) == list(range(1, n + 1)),
        f'numbers {[t[1] for t in after]}, progress {sorted(consumed)}, sync {sorted(origins)}',
    )
    only = _archive_of(fade(round(2.5 * L)))
    with mock.patch.object(webtoon, '_empty', lambda *_: False):
        whole, _, _ = pages(only)
    kept, _, _ = pages(only)
    check(
        'a strip with nothing on it at all still ships its last page, so a download is never empty',
        len(kept) == 1 and kept[0][1] == 1 and np.array_equal(kept[0][3], whole[-1][3]),
        f'{len(kept)} page(s) of {len(whole)}',
    )


def check_strip_decode_ahead() -> None:
    p = _strip_profile()
    src = _strip_cbz([900, 700, 1100, 800, 1000, 600, 1200, 900, 700, 1000], gutter=[(1, 300), (4, 500), (7, 200)])

    def cut(threads: int, entries=None):
        real = webtoon.STRIP_DECODE_THREADS
        webtoon.STRIP_DECODE_THREADS = threads
        try:
            got = entries(_strip_entries(src)) if entries else _strip_entries(src)
            return [(t[3].tobytes(), t[4], t[5]) for t in webtoon.strip_tiles(got, p, {}) if t[0] == 'tile']
        finally:
            webtoon.STRIP_DECODE_THREADS = real

    serial, ahead = cut(0), cut(webtoon.STRIP_DECODE_THREADS)
    check(
        'slices decoded ahead are cut into exactly the pages decoded one at a time',
        len(serial) > 3 and ahead == serial,
        f'{len(serial)} pages one at a time, {len(ahead)} ahead, same: {ahead == serial}',
    )

    lock, now, most, where, begun = threading.Lock(), [0], [0], set(), [0]
    real_rows = webtoon._strip_rows

    def slow(blob, q, width=None):
        with lock:
            now[0] += 1
            begun[0] += 1
            most[0] = max(most[0], now[0])
            where.add(threading.current_thread().name)
        time.sleep(0.05)
        try:
            return real_rows(blob, q, width)
        finally:
            with lock:
                now[0] -= 1

    pulled, added, gap, decoding = [0], [0], [0], [0]
    real_add = webtoon._Held.add

    def counted(entries):
        for e in entries:
            pulled[0] += 1
            yield e

    def add(self, a):
        added[0] += 1
        gap[0] = max(gap[0], pulled[0] - added[0])
        time.sleep(0.1)
        decoding[0] = max(decoding[0], begun[0] - added[0])
        return real_add(self, a)

    with mock.patch.object(webtoon, '_strip_rows', slow), mock.patch.object(webtoon._Held, 'add', add):
        slowed = cut(2, counted)
    check('and decoded slowly, the pages are still the same', slowed == serial)
    check(
        'the slices are decoded two at a time, off the thread that cuts them',
        most[0] == 2 and threading.current_thread().name not in where,
        f'at most {most[0]} at once, on {sorted(where)}',
    )
    check(
        'and, with the cutter the slower, never more than four slices decoded ahead of it',
        2 <= decoding[0] <= 4,
        f'at most {decoding[0]} slices decoded ahead of the rows the cutter took',
    )
    check(
        'while the archive is read at most seven entries ahead, the eight read for the strip width bar the first',
        0 < gap[0] <= 7,
        f'at most {gap[0]} entries read ahead of the rows the cutter took',
    )

    started = [0]

    def slower(blob, q, width=None):
        started[0] += 1
        time.sleep(0.2)
        return real_rows(blob, q, width)

    z = zipfile.ZipFile(io.BytesIO(src))
    order = sorted(z.infolist(), key=lambda i: cbz.natural_key(i.filename))
    with mock.patch.object(webtoon, '_strip_rows', slower):
        strip = webtoon.strip_tiles(cbz._entries(z, order), p, {})
        first = next(t for t in strip if t[0] == 'tile')
        running = any(t.name.startswith('strip-decode') for t in threading.enumerate())
        strip.close()
        closed = started[0]
        left = [t.name for t in threading.enumerate() if t.name.startswith('strip-decode')]
        time.sleep(0.5)
    check(
        'a download closed after its first page leaves no decoding behind, nor starts any',
        first is not None and running and not left and started[0] == closed < len(order),
        f'decoding while cutting: {running}; threads left: {left}; decodes started {closed} by the close, '
        f'{started[0]} after, of {len(order)}',
    )


def check_strip_rescue() -> None:
    p = _strip_profile()
    limit, w = p.height, p.width
    floor = int(limit * webtoon.STRIP_MIN_FILL)
    rng = np.random.default_rng(31)

    def art(n: int, sides=None) -> np.ndarray:
        a = rng.integers(0, 256, (n, w, 3), dtype=np.uint8)
        if sides is not None:
            a[:, :60] = a[:, -60:] = sides
        return a

    def band(n: int, level: int, spread: int) -> np.ndarray:
        noise = rng.integers(0, spread + 1, (n, w, 3))
        return np.clip(level - noise if level > 128 else level + noise, 0, 255).astype(np.uint8)

    def flat(n: int) -> np.ndarray:
        return _faint_lined(150 + rng.integers(-5, 6, (n, w, 3)))

    def smooth(n: int) -> np.ndarray:
        return _panel_strip(('smooth', n), width=w)

    def jobs(*parts: np.ndarray):
        return list(_tiles(_archive_of(np.concatenate(parts)), p))

    lined = flat(80)
    y = lined[:, 6:-6].astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    check(
        'premise: the near-flat band spreads past a gutter, within a flat band, with a dozen pixels far off a row',
        bool(((_spread(lined) > webtoon.STRIP_QUIET) & (_spread(lined) <= webtoon.STRIP_FAINT)).all())
        and int((np.abs(y - y.mean(axis=1, keepdims=True)) > 24).sum(axis=1).min()) >= 12,
        f'spread {_spread(lined).min()}..{_spread(lined).max()}',
    )

    mono = profiles.PROFILES['kobo-clara-hd-2e-bw']
    page = np.full((1000, mono.width), 128, np.uint8)
    page[:20], page[-20:] = 0, 255
    blob = pyvips.Image.new_from_memory(page.tobytes(), mono.width, 1000, 1, 'uchar').pngsave_buffer()
    placed = {}
    for fit in ('top', 'bottom'):
        q = dataclasses.replace(mono, fit=fit, autocrop=False, rotate_wide=False)
        g = pipeline._geometry(blob, q, mono.width, mono.height, mono=True)
        placed[fit] = (g.content[1], g.pad)
    check(
        'a top fit puts a short page at the top and pads it from its bottom edge',
        placed['top'] == (0, 255.0),
        f'{placed["top"]}',
    )
    check(
        'a bottom fit puts it at the foot and pads it from its top edge',
        placed['bottom'] == (mono.height - 1000, 0.0),
        f'{placed["bottom"]}',
    )

    for label, level in (('near-white', 255), ('near-black', 8)):
        tall, short = band(80, level, 18), band(40, level, 18)
        loud = _spread(tall) > webtoon.STRIP_QUIET
        check(
            f'premise: the {label} band is too noisy for a gutter in every row, and flat enough for a loose one',
            bool(loud.all()) and bool(((tall.min(axis=(1, 2)) >= 235) | (tall.max(axis=(1, 2)) <= 30)).all()),
            f'{int(loud.sum())}/{len(tall)} too noisy',
        )
        got = jobs(art(1190), tall, art(3000))
        check(
            f'a {label} band that no gutter tier takes ends the page, with the band',
            len(got[0][3]) == 1270 and np.array_equal(got[0][3][-80:], tall),
            f'page of {len(got[0][3])} rows, band 1190..1270',
        )
        check('and the page after it opens on artwork', _spread(got[1][3][:1]).max() > webtoon.STRIP_FAINT)
        got = jobs(art(1190), short, art(3000))
        check(
            f'but a {label} band only as tall as a gap between two lines of lettering does not',
            len(got[0][3]) >= floor,
            f'page of {len(got[0][3])} rows, band 1190..1230, fill floor {floor}',
        )
    past = jobs(art(1900, sides=60), band(80, 255, 18), art(3000, sides=60))
    check(
        'premise: a page cut in a loose band past the fold runs past it',
        len(past[0][3]) == 1900 and len(past[0][3]) > limit,
        f'{len(past[0][3])} rows',
    )
    sides = _sides(_shipped(past[0], p))
    unknown = _sides(_shipped((*past[0][:4], (None, None), past[0][5]), p))
    check('premise: its dark sides alone would pad it black', unknown == (0, 0, 0), f'{unknown}')
    check('it is padded in the colour of the band it was cut in', sides == (255, 255, 255), f'{sides}')
    light = past[1][3].min(axis=(1, 2)) >= 235
    lead = len(light) if light.all() else int(np.argmin(light))
    margin = round(limit * webtoon.STRIP_TOP_MARGIN)
    check(
        'and the page after keeps only the margin of the band, as it would of a gutter',
        0 < lead <= margin,
        f'{lead} light rows at the top, margin {margin}',
    )

    banded = np.concatenate([art(1190), flat(80), art(3000)])
    got = jobs(banded)
    check(
        'a band of near-flat rows ends the page in its middle, and the next page starts there',
        len(got[0][3]) == 1230 and np.array_equal(got[1][3][0], banded[1230]),
        f'page of {len(got[0][3])} rows, band 1190..1270',
    )
    got = jobs(art(1190), flat(40), art(3000))
    check(
        'but not one only as tall as a gap between two lines of lettering',
        len(got[0][3]) >= floor,
        f'page of {len(got[0][3])} rows, band 1190..1230',
    )
    got = jobs(art(1000), band(80, 255, 18), art(220), flat(80), art(3000))
    check('a loose gutter wins over a near-flat band nearer the fold', len(got[0][3]) == 1080, f'{len(got[0][3])} rows')
    got = jobs(art(1000), flat(80), art(920), flat(80), art(3000))
    check('and a band before the fold wins over one past it', len(got[0][3]) == 1040, f'{len(got[0][3])} rows')

    strip = np.concatenate([art(1250), smooth(100), art(150), smooth(60), art(3400)])
    with _unplanned():
        got = jobs(strip)
    first, second, third = (t[3] for t in got[:3])
    check(
        'premise: with no band either, the first page is cut through artwork between the fill floor and the fold',
        floor <= len(first) < limit and _spread(first[-1:]).max() > webtoon.STRIP_FAINT,
        f'{len(first)} rows',
    )
    start = next((i for i in range(len(strip)) if np.array_equal(strip[i], second[0])), -1)
    window = (len(first) - limit // 4, len(first) - round(limit * 0.04))
    check(
        'premise: the smooth stretch lies inside the window, clear of both ends of it',
        window[0] < 1250 and 1350 < window[1],
        f'window {window}, smooth 1250..1350',
    )
    check(
        'the next page starts back at the least busy row above the cut, inside the smooth stretch',
        1250 + 17 <= start < 1350 - 17,
        f'starts at row {start}, smooth 1250..1350',
    )
    repeat = _repeated(first, second, limit // 4)
    check(
        'repeating the end of the page before, at least 4% of a screen and at most a quarter',
        round(limit * 0.04) <= repeat <= limit // 4 and repeat == len(first) - start,
        f'{repeat} rows repeated',
    )
    check(
        'a page that starts that way and ends in artwork again is exactly one screen, so it needs no pad',
        len(second) == limit and _repeated(second, third, limit // 4) > 0,
        f'{len(second)} rows, the page after repeats {_repeated(second, third, limit // 4)}',
    )
    a, b = _shipped(got[0], p), _shipped(got[1], p)
    check(
        'the page cut through artwork ships at the foot of its screen, padded above',
        a.shape[:2] == (limit, w) and _uniform(a[: limit - len(first)]) is not None and _uniform(a[-1:]) is None,
        f'pad {_uniform(a[: limit - len(first)])} over {limit - len(first)} rows',
    )
    check(
        'and the page after carries on from the top of its own, with no pad anywhere',
        b.shape[:2] == (limit, w) and _uniform(b[:1]) is None and _uniform(b[-1:]) is None,
    )
    check(
        'the pad above takes the mono rule on the page top when it opened on no gutter',
        _uniform(a[: limit - len(first)]) == (255, 255, 255),
        f'{_uniform(a[: limit - len(first)])}',
    )
    bordered = dataclasses.replace(p, colour_pad='border')
    with _unplanned():
        opened = jobs(np.full((150, w, 3), 255, np.uint8), art(4000))[0]
    top = limit - len(opened[3])
    lit = _shipped(opened, bordered)
    dim = _shipped((*opened[:4], (None, None), 'bottom'), bordered)
    check(
        'premise: a page that opens on a white gutter and is cut through artwork, on a border-padding profile',
        opened[4][0] == 255.0 and opened[5] == 'bottom' and top > 0 and _uniform(dim[:top]) != (255, 255, 255),
        f'opened on {opened[4][0]}, anchored {opened[5]}, border pad {_uniform(dim[:top])}',
    )
    check(
        'even there the pad above is the gutter it opened on',
        _uniform(lit[:top]) == (255, 255, 255),
        f'{_uniform(lit[:top])}',
    )


def check_strip_plan() -> None:
    p = _strip_profile()
    limit, w = p.height, p.width
    margin = round(limit * webtoon.STRIP_TOP_MARGIN)
    rng = np.random.default_rng(37)

    def art(n: int, sides=None) -> np.ndarray:
        a = rng.integers(0, 256, (n, w, 3), dtype=np.uint8)
        if sides is not None:
            a[:, :60] = a[:, -60:] = sides
        return a

    def gutter(n: int, level: int = 255) -> np.ndarray:
        return np.full((n, w, 3), level, np.uint8)

    def archive(strip: np.ndarray, step=None) -> bytes:
        return _archive_of(*([strip] if step is None else [strip[i : i + step] for i in range(0, len(strip), step)]))

    def jobs(blob: bytes) -> list:
        return list(_tiles(blob, p))

    def both(strip: np.ndarray) -> tuple[list, list]:
        blob = archive(strip)
        with _unplanned():
            today = jobs(blob)
        return jobs(blob), today

    def find(strip: np.ndarray, piece: np.ndarray) -> int:
        j = int(np.argmax(piece.max(axis=(1, 2)) != piece.min(axis=(1, 2))))
        hits = np.flatnonzero((strip == piece[j]).all(axis=(1, 2)))
        return int(hits[0]) - j if len(hits) == 1 else -1

    def flat(rows: np.ndarray) -> bool:
        return len(np.unique(rows.reshape(-1, rows.shape[-1]), axis=0)) == 1

    def pad_width(a: np.ndarray) -> tuple[int, int]:
        cols = [flat(a[:, x : x + 1]) for x in range(a.shape[1])]
        left = cols.index(False) if False in cols else len(cols)
        right = cols[::-1].index(False) if False in cols else len(cols)
        return left, right

    def within(strip: np.ndarray, tiles: list, start: int, end: int) -> list:
        return [t for t in tiles if start <= find(strip, t[3]) < end]

    def fewest(span: int) -> int:
        k = 2
        while (k - (k - 1) * 0.04) * limit / span < 0.80:
            k += 1
        return k

    body = art(round(2.2 * limit))
    least = math.ceil((len(body) + margin) / 1.96)
    quiet = least + 40 - margin
    body[quiet : quiet + 40] = _panel_strip(('smooth', 40), width=w)
    second = art(round(2.2 * limit))
    strip = np.concatenate([gutter(150), body, gutter(150), second, gutter(150), art(600), gutter(150)])
    end = 150 + len(body)
    got, today = both(strip)
    pieces, before = within(strip, got, 0, end), within(strip, today, 0, end)
    heights = [len(t[3]) for t in pieces]
    check(
        "premise: today's rule cuts the artwork through, into pieces shown at different sizes",
        len(before) >= 2 and before[0][5] == 'bottom' and len({min(1.0, limit / len(t[3])) for t in before}) > 1,
        f'{[len(t[3]) for t in before]} rows',
    )
    h = heights[0]
    check(
        'a split artwork is cut into pieces of one height, taller than the screen here, so shrunk alike',
        len(pieces) >= 2 and h > limit and all(x == h for x in heights),
        f'{heights} rows, screen {limit}',
    )
    check('into no fewer pieces than today', len(pieces) >= len(before), f'{len(pieces)} against {len(before)}')
    starts = [find(strip, t[3]) for t in pieces]
    k, span = len(pieces), end - starts[0]
    best = math.ceil(span / (k - (k - 1) * 0.04))
    check(
        'shown no smaller than 80%, and at most 6% smaller than the largest size one height allows',
        limit / h >= 0.80 and best <= h <= best * 1.06,
        f'height {h}, at least {best}, size {limit / h:.3f}',
    )
    check(
        "from the artwork's first row, the gutter's margin above it kept, to the gutter under it",
        starts[0] == 150 - margin and starts[-1] + heights[-1] == end,
        f'starts {starts}, ends {starts[-1] + heights[-1]}, gutter at {end}',
    )
    check(
        'within that, the height is steered so that the cut falls in the quietest rows',
        150 + quiet <= starts[0] + h < 150 + quiet + 40,
        f'cut at {starts[0] + h}, quiet rows {150 + quiet}..{150 + quiet + 40}',
    )
    repeats = [a + len(t[3]) - b for a, t, b in zip(starts, pieces, starts[1:], strict=False)]
    check(
        'each piece repeats the end of the one before, 4% to 25% of a piece',
        all(round(0.04 * h) <= r <= round(0.25 * h) for r in repeats),
        f'{repeats} rows of {h}',
    )
    ships = [_shipped(t, p) for t in pieces]
    pads = {pad_width(a) for a in ships}
    want = (w - round(w * limit / h)) // 2
    check(
        'every piece ships at the panel size, the same pad at either side, none above or below',
        all(a.shape[:2] == (limit, w) and (i == 0 or not flat(a[:1])) and not flat(a[-1:]) for i, a in enumerate(ships))
        and len(pads) == 1
        and all(abs(x - want) <= 1 for x in next(iter(pads))),
        f'side pads {pads}, want {want}',
    )
    after = within(strip, got, end + 150 - margin, end + 150 + len(second))
    check(
        'the next artwork, after a gutter, is planned alike',
        len(after) >= 2 and len({len(t[3]) for t in after}) == 1 and all(t[5] == 'top' for t in after),
        f'{[len(t[3]) for t in after]} rows, anchored {[t[5] for t in after]}',
    )
    check("and the page after both is the one today's rule gives", np.array_equal(got[-1][3], today[-1][3]))
    sliced = jobs(archive(strip, 700))
    check(
        'and it is all cut the same when it comes in many entries',
        len(sliced) == len(got) and all(np.array_equal(a[3], b[3]) for a, b in zip(sliced, got, strict=True)),
        f'{[len(t[3]) for t in sliced]} against {[len(t[3]) for t in got]}',
    )

    for above, below, looks, want, label in (
        (255, 0, 20, (255, 255, 255), 'opens on a white gutter and ends in a black one'),
        (0, 255, 235, (0, 0, 0), 'opens on a black gutter and ends in a white one'),
        (None, 0, 235, (0, 0, 0), 'opens on no gutter and ends in a black one'),
    ):
        head = [] if above is None else [gutter(150, above)]
        body = art(round(2.2 * limit), sides=looks)
        strip = np.concatenate([*head, body, gutter(150, below), art(600), gutter(150)])
        pieces = within(strip, jobs(archive(strip)), 0, len(strip) - 900)
        alone = {_sides(_shipped((*t[:4], (None, None), 'top'), p)) for t in pieces}
        check(
            f'premise: an artwork that {label}, whose sides alone would pad it otherwise',
            len(pieces) >= 2 and len(pieces[0][3]) > limit and alone == {tuple(255 - v for v in want)},
            f'{len(pieces)} pieces, sides alone {alone}',
        )
        padded = {_sides(_shipped(t, p)) for t in pieces}
        check(
            f'every piece of an artwork that {label} takes the one pad colour of its first gutter',
            padded == {want},
            f'{padded}',
        )

    body = art(round(2.55 * limit))
    strip = np.concatenate([gutter(150), body, gutter(150), art(600), gutter(150)])
    end = 150 + len(body)
    got, today = both(strip)
    pieces, before = within(strip, got, 0, end), within(strip, today, 0, end)
    check(
        "premise: today's rule cuts an artwork in two, one piece shown below 80%",
        len(before) == 2 and min(limit / len(t[3]) for t in before) < 0.80 and fewest(len(body) + margin) == 3,
        f'{[len(t[3]) for t in before]} rows',
    )
    check(
        'the 80% floor takes a piece more than that, no smaller than 80% and of one height bar a short last',
        len(pieces) == 3
        and all(limit / len(t[3]) >= 0.80 for t in pieces)
        and len({len(t[3]) for t in pieces[:-1]}) == 1
        and len(pieces[-1][3]) <= len(pieces[0][3]),
        f'{[len(t[3]) for t in pieces]} rows',
    )

    body = art(round(2.4 * limit))
    stretch = round(limit / 0.80) + 60 - margin
    body[stretch : stretch + 40] = _panel_strip(('smooth', 40), width=w)
    strip = np.concatenate([gutter(150), body, gutter(150), art(600), gutter(150)])
    pieces = within(strip, jobs(archive(strip)), 0, 150 + len(body))
    check(
        'the allowance for a quiet cut never takes a piece below 80%, even with the quietest rows past it',
        len(pieces) == 2 and all(limit / len(t[3]) >= 0.80 for t in pieces),
        f'{[len(t[3]) for t in pieces]} rows, quiet rows from {150 + stretch}',
    )

    body = art(round(6.9 * limit))
    strip = np.concatenate([gutter(150), body, gutter(150), art(600), gutter(150)])
    end = 150 + len(body)
    got, today = both(strip)
    pieces, before = within(strip, got, 0, end), within(strip, today, 0, end)
    check(
        'premise: a long artwork today takes more pieces than the 80% floor asks for',
        len(before) > fewest(len(body) + margin),
        f'{len(before)} pieces today, {fewest(len(body) + margin)} would do',
    )
    check(
        'it is cut into as many as today, of one height',
        len(pieces) == len(before) and len({len(t[3]) for t in pieces[:-1]}) == 1,
        f'{[len(t[3]) for t in pieces]} rows',
    )

    span = round(2.1 * limit)
    placed = webtoon._place(np.linspace(1.0, 0.0, span + 20), span, limit, 3, limit)
    check(
        'where whole screens leave room to spare, the last piece still keeps at least half a screen',
        placed is not None and limit // 2 <= span - placed[1][-1] <= limit,
        f'{None if placed is None else span - placed[1][-1]} rows',
    )

    rows = art(5000)
    scored = webtoon._busy(rows, 17)
    check(
        'busyness is scored for every row of a long artwork, each as it would be alone',
        len(scored) == len(rows)
        and np.allclose(scored[2040:2060], webtoon._busy(rows[1900:2200], 17)[140:160])
        and np.allclose(scored[4090:4110], webtoon._busy(rows[4000:4300], 17)[90:110]),
        f'{len(scored)} scores for {len(rows)} rows',
    )
    asked = [3333, 2047, 2048, 123, 4999, 0]
    lazy = webtoon._Busy(rows, 17)
    one_by_one = np.array([float(lazy[np.array([i])][0]) for i in asked])
    check(
        'and scored on demand, as the planner reads it, a row scores as it does with the whole artwork read',
        np.allclose(one_by_one, scored[asked], rtol=1e-9, atol=0) and np.isnan(lazy.per).sum() > len(rows) // 2,
        f'{one_by_one} against {scored[asked]}, {int((~np.isnan(lazy.per)).sum())} of {len(rows)} rows scored',
    )

    body = art(round(2.2 * limit))
    loose = np.clip(255 - rng.integers(0, 19, (80, w, 3)), 0, 255).astype(np.uint8)
    strip = np.concatenate([gutter(150), body, loose, art(3000), gutter(150)])
    got = jobs(archive(strip))
    pieces = within(strip, got, 0, 150 + len(body))
    nxt = got[len(pieces)][3]
    light = nxt.min(axis=(1, 2)) >= 235
    lead = len(light) if light.all() else int(np.argmin(light))
    check(
        'premise: an artwork cut through that ends in a band too noisy for a gutter',
        len(pieces) >= 2 and len({len(t[3]) for t in pieces}) == 1 and bool((_spread(loose) > 15).all()),
        f'{[len(t[3]) for t in pieces]} rows',
    )
    check(
        'the page after it keeps only the margin of that band, as after any gutter',
        find(strip, pieces[-1][3]) + len(pieces[-1][3]) == 150 + len(body) and 0 < lead <= margin,
        f'{lead} light rows at the top, margin {margin}',
    )

    span = round(2.2 * limit)
    even = webtoon._even(art(span + 40), span, 4, limit)
    check(
        'asked for more pieces than whole screens can take, it takes fewer, at full size',
        even is not None and even[0] == limit and len(even[1]) == 3,
        f'{even}',
    )

    body = art(round(1.67 * limit))
    body[limit - 30 - margin : limit - margin] = _panel_strip(('smooth', 30), width=w)
    band = _faint_lined(150 + rng.integers(-5, 6, (80, w, 3)))
    strip = np.concatenate([gutter(150), body, band, art(2500), gutter(150)])
    got, before = both(strip)
    end = find(strip, before[1][3]) + len(before[1][3])
    pieces = within(strip, got, 0, end)
    heights = [len(t[3]) for t in pieces]
    check(
        'premise: an artwork no gutter ends within two screens, but a near-flat band just after',
        before[0][5] == 'bottom'
        and 150 + len(body) <= end < 150 + len(body) + 80
        and 2 * limit - (end - 150 + margin) > limit // 4
        and len(pieces) == 2,
        f'{heights} rows, ends at {end}, two screens would repeat {2 * limit - (end - 150 + margin)}',
    )
    starts = [find(strip, t[3]) for t in pieces]
    last = _shipped(pieces[-1], p)
    check(
        'where whole screens would repeat more than a quarter, they stay whole and the last ends short, '
        'repeating at least 4% though the quietest rows lie just above the cut',
        heights[0] == limit
        and limit // 2 <= heights[1] < limit
        and starts[1] + heights[1] == end
        and round(0.04 * limit) <= starts[0] + limit - starts[1] <= limit // 4,
        f'{heights} rows, repeat {starts[0] + limit - starts[1]}',
    )
    check(
        'shipped at full size, padded below like any page that ends before the fold',
        last.shape[:2] == (limit, w) and pad_width(last) == (0, 0) and flat(last[heights[1] :]),
    )

    strip = np.concatenate([gutter(150), art(9 * limit), gutter(150), art(600), gutter(150)])
    pulled = [0]

    def counted():
        for e in _strip_entries(archive(strip, 500)):
            pulled[0] += 1
            yield e

    first = next(t for t in webtoon.strip_tiles(counted(), p, {}) if t[0] == 'tile')
    check(
        "an artwork longer than eight screens is cut as it comes, by today's rule",
        first[5] == 'bottom' and len(first[3]) < limit,
        f'first page {len(first[3])} rows, anchored {first[5]}',
    )
    decoding = 2 * webtoon.STRIP_DECODE_THREADS
    check(
        'and no more than eight screens are read to find that out, bar the entries decoded ahead',
        pulled[0] * 500 <= 8 * limit + (2 + decoding) * 500 + 150,
        f'{pulled[0] * 500} rows read before the first page, eight screens {8 * limit}',
    )


def check_strip_scale_max() -> None:
    p = _strip_profile()
    check('the default cap is 2.0', p.strip_scale_max == 2.0, f'{p.strip_scale_max}')
    limit = round(p.width * p.aspect)

    def cut(src: bytes, prof) -> list[np.ndarray]:
        z = zipfile.ZipFile(io.BytesIO(b''.join(cbz.repack_iter(io.BytesIO(src), prof, 1))))
        out = []
        for n in sorted(n for n in z.namelist() if n[0].isdigit()):
            im = pyvips.Image.new_from_buffer(z.read(n), '').colourspace('b-w')[0]
            out.append(np.ndarray(buffer=im.write_to_memory(), dtype=np.uint8, shape=(im.height, im.width)))
        return out

    def artwork(page: np.ndarray) -> tuple[int, int]:
        cols = np.flatnonzero(page.max(axis=0).astype(np.int16) - page.min(axis=0) > 0)
        return int(cols[0]), int(cols[-1] - cols[0] + 1)

    src = _strip_cbz([1200, 900, 1200], width=400)
    full = cut(src, dataclasses.replace(p, strip_scale_max=profiles.UPSCALE_MAX_CEILING))
    capped = cut(src, p)
    check(
        'a capped strip still ships every page at exactly the panel size',
        bool(capped) and {a.shape for a in capped} == {(limit, p.width)},
        f'{sorted({a.shape for a in capped})}',
    )
    spans = [artwork(a) for a in capped]
    check(
        'and its artwork is the slice enlarged by the cap alone, centred between margins',
        all(abs(w - 800) <= 4 and abs(x - (p.width - 800) // 2) <= 4 for x, w in spans),
        f'(left, width) {sorted(set(spans))}',
    )
    check(
        'uncapped, the artwork still fills the panel width',
        bool(full) and all(artwork(a)[1] >= p.width - 4 for a in full),
        f'{sorted({artwork(a) for a in full})}',
    )
    check('and the capped strip takes fewer pages', len(capped) < len(full), f'{len(capped)} vs {len(full)}')
    loose = cut(src, dataclasses.replace(p, strip_scale_max=4.0))
    check(
        'a cap the slices never reach changes nothing',
        len(loose) == len(full) and all(np.array_equal(a, b) for a, b in zip(loose, full, strict=False)),
    )

    rng = np.random.default_rng(12)
    first = rng.integers(0, 256, (900, 400, 3), np.uint8)
    wider = rng.integers(0, 256, (900, 500, 3), np.uint8)
    try:
        mixed = cut(_archive_of(first, wider, first), p)
        err = ''
    except Exception as exc:
        mixed, err = [], repr(exc)
    check(
        'slices of another width are fitted to the strip the most common slice width sets',
        bool(mixed) and all(abs(artwork(a)[1] - 800) <= 4 for a in mixed),
        err or f'{sorted({artwork(a) for a in mixed})}',
    )

    def opened_by(head: np.ndarray, width: int) -> list[tuple[int, int]]:
        body = [rng.integers(0, 256, (600, width, 3), np.uint8) for _ in range(4)]
        try:
            return sorted({artwork(a) for a in cut(_archive_of(head, *body), p)})
        except Exception as exc:
            return [(-1, repr(exc))]

    logo = rng.integers(0, 256, (200, 300, 3), np.uint8)
    spans = opened_by(logo, 800)
    check(
        'a narrow logo ahead of the slices does not narrow the strip: every page still fills the panel',
        bool(spans) and all(w >= p.width - 4 for _, w in spans),
        f'(left, width) {spans}',
    )
    jacket = rng.integers(0, 256, (300, 1000, 3), np.uint8)
    spans = opened_by(jacket, 400)
    check(
        'nor does a wide cover ahead of them lift the cap: the strip stays at the slices enlarged by the cap',
        bool(spans) and all(abs(w - 800) <= 4 for _, w in spans),
        f'(left, width) {spans}',
    )

    key = cache_mod.render_key('http://x/p/1', p, None)
    check(
        'the cap is not part of the render key, since it only changes how a download is cut',
        key == cache_mod.render_key('http://x/p/1', dataclasses.replace(p, strip_scale_max=1.5), None),
    )
    for cap, good in ((0.99, False), (8.01, False), (1.0, True), (8.0, True)):
        taken = not _refusal(dataclasses.replace(p, strip_scale_max=cap))
        check(f'strip_scale_max={cap} is {"taken" if good else "refused"}', taken == good)


def check_reslice() -> None:
    p = _strip_profile()
    limit = round(p.width * p.aspect)
    floor = int(limit * webtoon.STRIP_MIN_FILL)
    check('the webtoon profiles ask to be re-cut', p.reslice)
    for name in sorted(n for n, q in profiles.PROFILES.items() if q.reslice):
        shipped = profiles.PROFILES[name]
        z = zipfile.ZipFile(io.BytesIO(b''.join(cbz.repack_iter(io.BytesIO(_strip_cbz([1280, 1000])), shipped, 1))))
        names = [n for n in z.namelist() if n[0].isdigit()]
        suffix = {'image/webp': '.webp', 'image/jpeg': '.jpg'}.get(shipped.mime, '.png')
        sizes = {(i.width, i.height) for i in (pyvips.Image.new_from_buffer(z.read(n), '') for n in names)}
        check(
            f'{name} re-cuts a strip into panel-sized pages in its own format',
            bool(names) and all(n.endswith(suffix) for n in names) and sizes == {(shipped.width, shipped.height)},
            f'{names[:2]} {sizes}',
        )

    heights = [1280, 1000, 1000, 1, 1280, 640, 1000]
    src = _strip_cbz(heights)
    recut = b''.join(cbz.repack_iter(io.BytesIO(src), p, 1))
    pages = _pages_of(recut)
    recut_tiles = [t[3] for t in _tiles(src, p)]
    cuts = [len(t) for t in recut_tiles]

    check('a re-cut strip still produces pages', bool(pages) and len(pages) == len(cuts), f'{len(pages)}')
    sizes = {(w, h) for _, w, h in pages}
    check(
        'every page ships at exactly the panel size, so with the status bar off the zoom is 1.0',
        sizes == {(p.width, limit)},
        f'{sizes}',
    )
    short = [h for h in cuts[:-1] if h < floor]
    check('and, with no gutter in reach, none is cut shorter than the fill floor bar the last', not short, f'{short}')

    scaled = 0
    for i in range(len(heights)):
        one = pyvips.Image.new_from_buffer(zipfile.ZipFile(io.BytesIO(src)).read(f'{i:04d}.png'), '')
        scaled += pipeline.fit_to_width(one, p.width, p).height
    repeats = [_repeated(a, b, max(limit, len(a)) // 4 + 1) for a, b in itertools.pairwise(recut_tiles)]
    shown = [max(limit, len(a)) for a in recut_tiles[:-1]]
    check(
        'every row of the strip is cut into a page, once, bar what a page repeats of the one before',
        sum(cuts) - sum(repeats) == scaled,
        f'{sum(cuts)} cut, {sum(repeats)} repeated, vs {scaled} in',
    )
    check('premise: with no gutter in reach, pages do repeat some of the one before', any(repeats), f'{repeats}')
    check(
        'and a repeat is at least 4% and at most a quarter of the page before, as far as it is shown',
        all(r == 0 or round(n * 0.04) <= r <= round(n * 0.25) for r, n in zip(repeats, shown, strict=True)),
        f'{repeats}, pages {shown}, screen {limit}',
    )
    check('a one-pixel entry does not derail it', len(pages) >= 3, f'{len(pages)} pages')
    check(
        'the page numbers are wide enough to sort past 9999',
        all(re.fullmatch(r'\d{5}\.(png|jpg)', n) for n, _, _ in pages),
        f'{pages[0][0]}',
    )
    check('non-image entries are still carried over', 'ComicInfo.xml' in zipfile.ZipFile(io.BytesIO(recut)).namelist())

    scale = p.width / 800
    band, deep = 990, 24
    lo, hi = round(band * scale), round((band + deep) * scale)
    check('the gutter really is inside the window', floor <= lo and hi <= limit, f'{lo}..{hi} in {floor}..{limit}')

    def cut(blob):
        return [t[3] for t in _tiles(blob, p)]

    def tiles(blob):
        return [len(t) for t in cut(blob)]

    seam = tiles(_strip_cbz([1280, 1280], gutter=(0, band)))[0]
    check(
        'the cut is drawn to a quiet row rather than the nominal one',
        lo - 6 <= seam <= hi + 6,
        f'cut at {seam}, gutter spans {lo}..{hi}, panel would be {limit}',
    )
    check(
        'and to the far side of it, so the page fills up',
        seam >= (lo + hi) // 2,
        f'cut at {seam}, gutter spans {lo}..{hi}',
    )

    reach = round(limit * webtoon.STRIP_OVERSHOOT)
    low = int(limit * webtoon.STRIP_GUTTER_FLOOR)

    def at(frac):
        return round(frac * limit / scale)

    def band(frac):
        return round(at(frac) * scale), round((at(frac) + 24) * scale)

    lo60, hi60 = band(0.60)
    t = tiles(_strip_cbz([1280, 1280], gutter=(0, at(0.60))))
    check(
        'a gutter well above the old 85% floor now ends the page',
        lo60 - 4 <= t[0] <= hi60 + 4 and t[0] < floor,
        f'page {t[0]}, gutter {lo60}..{hi60}, old floor {floor}',
    )
    lo30, hi30 = band(0.30)
    t = tiles(_strip_cbz([1280, 1280], gutter=(0, at(0.30))))
    check(
        'but one below the gutter floor still does not, nor drags the cut up to it',
        t[0] >= floor and not (lo30 - 4 <= t[0] <= hi30 + 4),
        f'page {t[0]}, gutter {lo30}..{hi30}, gutter floor {low}, fill floor {floor}',
    )
    lo105, _ = band(1.05)
    past_fold = _strip_cbz([1280, 1280], gutter=(0, at(1.05)))
    t = tiles(past_fold)
    check(
        'with nothing above the fold, a gutter just past it is taken',
        limit < t[0] <= reach and lo105 - 4 <= t[0] <= lo105 + 4,
        f'page {t[0]}, gutter starts {lo105}, panel {limit}, reach {reach}',
    )
    check(
        'no page is shrunk below half size',
        1 / webtoon.STRIP_OVERSHOOT >= 0.50 - 1e-9,
        f'overshoot {webtoon.STRIP_OVERSHOOT} shrinks to {1 / webtoon.STRIP_OVERSHOOT:.0%}',
    )
    beyond = at(webtoon.STRIP_OVERSHOOT + 0.10)
    with _unplanned():
        t_far = tiles(_strip_cbz([1280, 1280], gutter=(0, beyond) if beyond < 1280 else (1, beyond - 1280)))
    check(
        'a gutter further past it than the overshoot is not',
        round(beyond * scale) > reach and t_far[0] <= limit,
        f'page {t_far[0]}, gutter at {round(beyond * scale)}, reach {reach}',
    )
    t = tiles(_strip_cbz([1280, 1280], gutter=[(0, at(0.60)), (0, at(1.05))]))
    check(
        'given a gutter either side of the fold, the unshrunk one wins',
        lo60 - 4 <= t[0] <= hi60 + 4,
        f'page {t[0]}',
    )

    t = tiles(_strip_cbz([1280, 1280], gutter=(0, at(0.60)), noise=12))
    check(
        'a gutter with a little noise in it, enlarged with its slice, still counts as one',
        lo60 - 4 <= t[0] <= hi60 + 4,
        f'page {t[0]}, gutter {lo60}..{hi60}',
    )

    native = round(1280 * scale)
    g60, deep60 = round(0.60 * limit), round(24 * scale)
    noisy = _strip_cbz([native, native], width=p.width, gutter=(0, g60, deep60), noise=15)
    drawn = pyvips.Image.new_from_buffer(zipfile.ZipFile(io.BytesIO(noisy)).read('0000.png'), '')
    rows = np.ndarray(buffer=drawn.write_to_memory(), dtype=np.uint8, shape=(drawn.height, drawn.width, 3))
    spreads = rows[g60 : g60 + deep60].astype(np.int16)
    spreads = spreads.max(axis=(1, 2)) - spreads.min(axis=(1, 2))
    check(
        'premise: drawn at the panel width, the noisy gutter spreads exactly 15',
        drawn.width == p.width and bool((spreads == 15).all()),
        f'{drawn.width} wide, spreads {sorted(set(spreads.tolist()))}',
    )
    t = tiles(noisy)
    check(
        'and a gutter as noisy as that still counts as one',
        g60 - 4 <= t[0] <= g60 + deep60 + 4,
        f'page {t[0]}, gutter {g60}..{g60 + deep60}',
    )
    lead_rows = round((limit + 4) / scale)
    t = tiles(_strip_cbz([lead_rows, 1280], gutter=(1, at(1.05) - lead_rows)))
    check(
        'a gutter past the fold is seen even when it is still in the next slice',
        limit < t[0] <= reach and lo105 - 4 <= t[0] <= lo105 + 4,
        f'page {t[0]}, gutter starts {lo105}, first slice ends at {round(lead_rows * scale)}',
    )
    t = tiles(_strip_cbz([at(1.05)]))
    check(
        'the strip running out is no reason to shrink its last page',
        len(t) == 2 and max(t) <= limit,
        f'{t}',
    )

    def strip_of(blob):
        z = zipfile.ZipFile(io.BytesIO(blob))
        parts = [
            webtoon._strip_rows(z.read(n), p) for n in sorted(z.namelist(), key=cbz.natural_key) if cbz.is_image(n)
        ]
        return np.concatenate([x for x in parts if x is not None])

    def blank_rows(rows):
        s = rows.astype(np.int16)
        lo, hi = s.min(axis=(1, 2)), s.max(axis=(1, 2))
        return (hi - lo <= webtoon.STRIP_QUIET) & ((lo >= 235) | (hi <= 30))

    minrun = max(1, round(limit * webtoon.STRIP_GUTTER_MIN))

    def flat_rows(rows):
        s = rows.astype(np.int16)
        return s.max(axis=(1, 2)) - s.min(axis=(1, 2)) <= webtoon.STRIP_QUIET

    def droppable(rows):
        s = rows.astype(np.int16)
        near = s.max(axis=(1, 2)) - s.min(axis=(1, 2)) <= webtoon.STRIP_FAINT
        soft = near & ~blank_rows(rows)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], soft.astype(np.int8), [0]])))
        artwork = np.zeros(len(rows), bool)
        for start, stop in zip(edges[::2], edges[1::2], strict=True):
            artwork[start:stop] = stop - start >= minrun
        return near & ~artwork

    def only_gutter_gone(blob, pieces):
        strip = strip_of(blob)
        blank = droppable(strip)
        i = gone = prev = 0
        for piece in pieces:
            for back in range(min(max(limit, prev) // 4, i, len(piece)), 0, -1):
                if not np.array_equal(strip[i - back], piece[0]) or blank[i - back : i].all():
                    continue
                if np.array_equal(strip[i - back : i], piece[:back]):
                    i -= back
                    break
            j, prev = 0, len(piece)
            while j < len(piece):
                if i == len(strip):
                    return False, gone, 'output ran past the strip'
                if np.array_equal(strip[i], piece[j]):
                    i, j = i + 1, j + 1
                elif blank[i]:
                    i, gone = i + 1, gone + 1
                else:
                    return False, gone, f'artwork row {i} is missing'
        rest = blank[i:]
        return bool(rest.all()), gone + len(rest), 'artwork dropped off the end' if not rest.all() else ''

    margin = round(limit * webtoon.STRIP_TOP_MARGIN)

    f105, deep, tall = round(1.05 * limit), round(60 * scale), round(80 * scale)
    faint = _strip_cbz(
        [native, native],
        width=p.width,
        gutter=[(0, f105, deep), (0, f105 + deep, tall, (252, 252, 252), 16)],
    )
    band = strip_of(faint)[f105 + deep + 4 : f105 + deep + tall - 4]
    light = band.min(axis=(1, 2)) >= 235
    check(
        'the faint band is light everywhere and blank nowhere, as intended',
        bool(light.all()) and not blank_rows(band).any(),
        f'{int(light.sum())}/{len(band)} light, {int(blank_rows(band).sum())} blank',
    )
    fp = cut(faint)
    kept = fp[1][margin:]
    check(
        'faint artwork under a gutter is not swallowed with it',
        len(kept) and not blank_rows(kept[:1]).any() and bool((kept[:40].min(axis=(1, 2)) >= 235).all()),
        f'row after the margin blank: {bool(blank_rows(kept[:1]).any())}',
    )
    past = _strip_cbz([native, native], width=p.width, gutter=(0, f105, deep), noise=15)
    opened = cut(past)[1]
    check(
        'a page opening on a gutter noisy up to 15 trims it like a clean one',
        len(opened) > margin and np.array_equal(opened[margin], strip_of(past)[f105 + deep]),
        f'{len(opened)} rows',
    )

    fold = round(1.05 * limit)
    floating = _archive_of(
        _panel_strip(
            ('art', fold),
            ('white', 100),
            ('grey', 2),
            ('black', 4),
            ('grey', 2),
            ('white', 400),
            ('art', limit),
            width=p.width,
        )
    )
    floating_short = _archive_of(
        _panel_strip(
            ('art', fold),
            ('white', 100),
            ('grey', 2),
            ('black', 4),
            ('grey', 2),
            ('white', 24),
            ('art', limit),
            width=p.width,
        )
    )
    faint_line = (240 - np.random.default_rng(9).integers(0, 21, (3, p.width, 3))).astype(np.uint8)
    faint_lined = _archive_of(
        np.concatenate(
            [
                _panel_strip(('art', fold), ('white', 100), width=p.width),
                faint_line,
                _panel_strip(('white', 400), ('art', limit), width=p.width, seed=9),
            ]
        )
    )
    faint_mark = np.full((10, p.width, 3), 255, np.uint8)
    faint_mark[:, 400:900:6] = 183
    faint_marked = _archive_of(
        np.concatenate(
            [
                _panel_strip(('art', fold), ('white', 100), width=p.width),
                faint_mark,
                _panel_strip(('white', 400), ('art', limit), width=p.width, seed=10),
            ]
        )
    )
    banded = _archive_of(
        _panel_strip(('art', fold), ('white', 100), ('grey', 60), ('white', 400), ('art', limit), width=p.width)
    )
    dusk = _archive_of(
        _panel_strip(('art', fold), ('white', 100), ('grey', 2), ('black', 150), ('art', limit), width=p.width)
    )
    speck = _panel_strip(('white', 8), width=p.width)
    speck[:, 300:1000:40] = 0
    ellipsis = _archive_of(
        np.concatenate(
            [
                _panel_strip(('art', fold), ('white', 100), width=p.width),
                speck,
                _panel_strip(('white', 400), ('art', limit), width=p.width, seed=8),
            ]
        )
    )
    bordered = _archive_of(
        _panel_strip(('art', fold), ('black', 4), ('grey', 2), ('white', 1000), ('art', limit), width=p.width)
    )

    everything = [
        _strip_cbz(heights),
        past_fold,
        _strip_cbz([1280, 1000, 1280, 640], gutter=[(0, at(1.05)), (2, 300)]),
        _strip_cbz([1280, 1280], gutter=(0, at(1.05), 150)),
        _strip_cbz([1500, 1280], gutter=[(0, 1120, 380), (1, 0, 100)]),
        faint,
        floating,
        floating_short,
        faint_lined,
        faint_marked,
        banded,
        dusk,
        ellipsis,
        bordered,
    ]
    verdicts, tallest = [], 0
    for b in everything:
        pieces = cut(b)
        verdicts.append(only_gutter_gone(b, pieces))
        tallest = max(tallest, *(len(t) for t in pieces))
    check(
        'no row of artwork is ever lost; only gutter, and the thin lines in it, is dropped',
        all(ok for ok, _, _ in verdicts),
        '; '.join(f'fixture {k}: {why}' for k, (ok, _, why) in enumerate(verdicts) if not ok),
    )
    check(
        'and some gutter really was dropped, so that is not vacuous',
        sum(g for _, g, _ in verdicts) > 0,
        f'{[g for _, g, _ in verdicts]} rows',
    )
    check('and no tile ever runs past the overshoot', tallest <= reach, f'tallest {tallest}, reach {reach}')

    def blank_at_top(tile):
        g = blank_rows(tile)
        return len(g) if g.all() else int(np.argmin(g))

    t = cut(_strip_cbz([1280, 1280], gutter=(0, at(1.05), 150)))
    check(
        'a page that would open on a deep gutter keeps only the margin of it',
        blank_at_top(t[1]) == margin,
        f'{blank_at_top(t[1])} blank rows at the top, margin {margin}',
    )
    t = cut(_strip_cbz([1500, 1280], gutter=[(0, 1120, 380), (1, 0, 12)]))
    check(
        'even when that gutter runs on into the next entry',
        blank_at_top(t[1]) == margin and round(12 * scale) < margin,
        f'{blank_at_top(t[1])} blank rows at the top, margin {margin}, second entry adds {round(12 * scale)}',
    )
    night = cut(_strip_cbz([1280, 1280], gutter=(0, at(1.05), 150, (6, 6, 8))))
    check(
        'black gutter is dropped the same as white',
        blank_at_top(night[1]) == margin,
        f'{blank_at_top(night[1])} blank rows at the top',
    )
    t = cut(_strip_cbz([1280, 1280], gutter=(0, 0, 150)))
    check(
        'the first page of the strip does not open on gutter either',
        blank_at_top(t[0]) == margin,
        f'{blank_at_top(t[0])} blank rows at the top',
    )
    t = cut(_strip_cbz([1280, 1280], gutter=(0, at(1.05), 16)))
    check(
        'a gutter shorter than the margin is left as it is',
        minrun <= blank_at_top(t[1]) < margin,
        f'{blank_at_top(t[1])} blank rows at the top, margin {margin}',
    )
    grey = cut(_strip_cbz([1280, 1280], gutter=(0, at(1.05), 150, (128, 128, 128))))
    check(
        'a flat grey run at the top of a page is artwork, and stays',
        blank_at_top(grey[1]) == 0 and len(grey[1]) and _spread(grey[1][:100]).max() <= webtoon.STRIP_QUIET,
        f'{blank_at_top(grey[1])} blank rows at the top',
    )
    middle = _strip_cbz([1280, 1280], gutter=(0, at(0.30), 60))
    mid, held = cut(middle), strip_of(middle)
    check(
        'a gutter in the middle of a page is left whole',
        int(blank_rows(mid[0]).sum()) == int(blank_rows(held[: len(mid[0])]).sum()) > margin,
        f'{int(blank_rows(mid[0]).sum())} blank rows kept',
    )
    grey_line = [
        (0, at(1.05), 1, (154, 154, 154)),
        (0, at(1.05) + 1, 1280 - at(1.05) - 1),
        (1, 0, 400),
    ]
    g4 = cut(_strip_cbz([1280, 1280], gutter=grey_line))
    worst = max(float(blank_rows(t).mean()) for t in g4[:-1])
    check(
        'no page is left holding nothing but gutter',
        worst < 0.90,
        f'{len(g4)} pages, the blankest {worst:.0%} blank',
    )
    end = cut(_strip_cbz([1280, 800], gutter=(1, 400, 400)))
    check(
        'a strip that ends on gutter leaves no blank last page',
        not blank_rows(end[-1]).all(),
        f'{len(end)} pages, last {len(end[-1])} rows',
    )

    def opens_on(tile):
        return 'artwork' if len(tile) > margin and not flat_rows(tile[margin : margin + 1]).any() else 'a flat row'

    fl = cut(floating)
    check(
        'a line floating in a gutter goes with the gutter, so the page after opens on artwork',
        len(fl) > 1 and blank_at_top(fl[1]) == margin and opens_on(fl[1]) == 'artwork',
        f'{blank_at_top(fl[1])} blank rows at the top, then {opens_on(fl[1])}',
    )
    fs = cut(floating_short)
    ink = int(np.argmin(flat_rows(fs[1]))) if len(fs) > 1 and not flat_rows(fs[1]).all() else 0
    white = len(fs) > 1 and bool((fs[1][:ink].min(axis=(1, 2)) >= 235).all())
    check(
        'even when the gutter under the line is shorter than the margin',
        0 < ink <= margin and white,
        f'{ink} flat rows before the artwork, all white: {white}',
    )
    spreads = [int(x.astype(np.int16).max() - x.min()) for x in (faint_line, faint_mark)]
    check(
        'premise: the faint line is not flat, and the faint mark as faint as a real one measured',
        spreads[0] > webtoon.STRIP_QUIET and spreads[1] == 72,
        f'spreads {spreads}',
    )
    fz = cut(faint_lined)
    check(
        'a faint, noisy line floating in a gutter goes with it too',
        len(fz) > 1 and blank_at_top(fz[1]) == margin and not any(np.array_equal(r, faint_line[0]) for r in fz[1]),
        f'{blank_at_top(fz[1])} blank rows at the top of the page after',
    )
    fm = cut(faint_marked)
    check(
        'but a faint mark stays',
        len(fm) > 1 and any(np.array_equal(r, faint_mark[0]) for r in fm[1][: margin + len(faint_mark)]),
        f'{blank_at_top(fm[1])} blank rows at the top of the page after',
    )
    grey_row = _panel_strip(('grey', 1), width=p.width)[0]
    bn = cut(banded)
    kept = sum(np.array_equal(r, grey_row) for r in bn[1]) if len(bn) > 1 else 0
    check(
        'a flat grey band as tall as a gutter, floating in one, is artwork and stays',
        kept == 60,
        f'{kept} of its 60 rows on the page after',
    )
    dk = cut(dusk)
    top_dark = bool(len(dk) > 1 and (dk[1][:margin].max(axis=(1, 2)) <= 30).all())
    check(
        'white gutter turning black drops through the black, the last gutter before the artwork',
        len(dk) > 1 and top_dark and opens_on(dk[1]) == 'artwork',
        f'margin all black: {top_dark}, then {opens_on(dk[1]) if len(dk) > 1 else "nothing"}',
    )
    el = cut(ellipsis)
    check(
        'but a speck of ink in a gutter - a lone ellipsis - is artwork, and stays',
        len(el) > 1 and any(np.array_equal(r, speck[0]) for r in el[1][: margin + len(speck)]),
        f'{blank_at_top(el[1])} blank rows at the top of the page after',
    )
    bd = cut(bordered)
    check(
        'a panel cut past the fold keeps its bottom border',
        len(bd) > 1 and bool((bd[0][-6:-2].max(axis=(1, 2)) <= 30).all()),
        f'last rows of the page: {bd[0][-6:, 0, 0].tolist()}',
    )
    check(
        'and the page after opens on artwork, not on a screen of gutter',
        len(bd) > 1 and blank_at_top(bd[1]) == margin and opens_on(bd[1]) == 'artwork',
        f'{blank_at_top(bd[1])} blank rows at the top, then {opens_on(bd[1])}',
    )

    for name, q in sorted(profiles.PROFILES.items()):
        if not q.reslice:
            continue
        s = min(q.width / 800, q.strip_scale_max)
        screen = q.height / s
        top, tall = round(0.6 * screen), round(0.02 * screen)
        source = np.random.default_rng(11).integers(0, 256, (round(1.2 * screen), 800, 3), dtype=np.uint8)
        source[top : top + tall] = 0
        source[top : top + tall, [0, 799]] = 18
        edged = _archive_of(source)
        rows = webtoon._strip_rows(zipfile.ZipFile(io.BytesIO(edged)).read('0000.png'), q, round(800 * s))
        rows = rows[round((top + 3) * s) : round((top + tall - 3) * s)]
        spread = int((rows.max(axis=(1, 2)).astype(np.int16) - rows.min(axis=(1, 2))).min())
        check(
            f'premise, {name}: the light edge of a black gutter survives the upscale',
            spread > webtoon.STRIP_QUIET,
            f'the flattest gutter row spreads {spread}',
        )
        first = len(next(_tiles(edged, q))[3])
        lo, hi = round(top * s), round((top + tall) * s)
        check(
            f'{name}: a black gutter with a light edge column, as real WebP slices have, is still a gutter',
            lo - 4 <= first <= hi + 4,
            f'page {first}, gutter {lo}..{hi}',
        )

    source = np.random.default_rng(12).integers(0, 256, (1900, 800, 3), dtype=np.uint8)
    source[1120:1270] = 0
    source[1120:1270, [0, 799]] = 18
    night_edged = cut(_archive_of(source))
    dark = night_edged[1][:, 8:-8].max(axis=(1, 2)) <= 30 if len(night_edged) > 1 else np.zeros(0, bool)
    top = len(dark) if dark.all() else int(np.argmin(dark))
    check(
        'and a page that would open on one keeps only the margin of it',
        margin <= top <= margin + 3,
        f'{top} dark rows at the top, margin {margin}',
    )

    tall = zipfile.ZipFile(io.BytesIO(b''.join(cbz.repack_iter(io.BytesIO(past_fold), p, 1))))
    first = pyvips.Image.new_from_buffer(tall.read('00001.png'), '').colourspace('srgb')
    a = np.ndarray(buffer=first.write_to_memory(), dtype=np.uint8, shape=(first.height, first.width, first.bands))
    check(
        'a page that ran past the fold still ships at exactly the panel size',
        (first.width, first.height) == (p.width, limit),
        f'{first.width}x{first.height}',
    )

    def pad_width(cols, edge):
        n = 0
        for c in cols:
            if not (a[:, c] == a[:, edge]).all():
                break
            n += 1
        return n

    left = pad_width(range(first.width), 0)
    right = pad_width(range(first.width - 1, -1, -1), first.width - 1)
    content = first.width - left - right
    check(
        'shrunk to fit and padded, rather than cropped',
        left >= 10 and right >= 10 and abs(left - right) <= 2,
        f'pad {left} left, {right} right',
    )
    check(
        'by no more than the overshoot allows',
        content >= p.width / webtoon.STRIP_OVERSHOOT - 2,
        f'content {content} px of {p.width}, floor {p.width / webtoon.STRIP_OVERSHOOT:.0f}',
    )

    wrapped = zipfile.ZipFile(
        io.BytesIO(b''.join(cbz.repack_iter(io.BytesIO(src), p, 1, cover=fake_page(9, 800, 1200))))
    )
    covered = sorted(n for n in wrapped.namelist() if n[0].isdigit())
    front = pyvips.Image.new_from_buffer(wrapped.read(covered[0]), '')
    check(
        'a prepended 2:3 cover fills exactly one screen, so page 1 opens at zoom 1.0',
        (front.width, front.height) == (p.width, limit),
        f'{front.width}x{front.height} for a {p.width}x{limit} screen',
    )
    check(
        'a prepended cover is numbered as wide as the pages after it',
        len({len(n.split('.')[0]) for n in covered}) == 1 and covered[0].startswith('00000.'),
        f'{covered[:3]}',
    )

    box = profiles.PROFILES['kindle-colorsoft-1-2']
    boxed = sorted(
        n
        for n in zipfile.ZipFile(
            io.BytesIO(b''.join(cbz.repack_iter(io.BytesIO(src), box, 1, cover=fake_page(9, 800, 1200))))
        ).namelist()
        if n[0].isdigit()
    )
    check('a paged profile still names its cover 0000', boxed[0].split('.')[0] == '0000', f'{boxed[:2]}')
    plain = _pages_of(b''.join(cbz.repack_iter(io.BytesIO(src), box, 1)))
    check(
        'a paged profile is left alone by all of this',
        len(plain) == len(heights) and all(re.fullmatch(r'\d{4}\.(png|jpg)', n) for n, _, _ in plain),
        f'{len(plain)} pages, first {plain[0][0]}',
    )
    off = dataclasses.replace(p, reslice=False)
    check(
        'and so is a strip profile with the re-cut turned off',
        len(_pages_of(b''.join(cbz.repack_iter(io.BytesIO(src), off, 1)))) == len(heights),
    )


def check_family_duplicates() -> None:
    def kin(a: str, b: str) -> bool:
        first, second = a.split('-'), b.split('-')
        shared = 0
        for x, y in zip(first, second, strict=False):
            if x != y:
                break
            shared += 1
        return shared >= 2

    def shape(p) -> tuple:
        return tuple(sorted((f.name, getattr(p, f.name)) for f in dataclasses.fields(p) if f.name != 'name'))

    names = sorted(profiles.PROFILES)
    twinned = [
        (a, b)
        for i, a in enumerate(names)
        for b in names[i + 1 :]
        if kin(a, b) and shape(profiles.PROFILES[a]) == shape(profiles.PROFILES[b])
    ]
    check(
        'premise: the family test sees past a generation suffix',
        kin('kobo-elipsa', 'kobo-elipsa-2e')
        and kin('kindle-pw-3-4', 'kindle-pw-5')
        and not kin('kobo-clara-hd-2e-bw', 'kobo-glo-hd')
        and not kin('kobo-forma', 'kobo-sage'),
    )
    check(
        'no device family carries the same profile twice over',
        not twinned,
        '; '.join(f'{a} = {b}' for a, b in twinned),
    )
    subject = profiles.PROFILES[sorted(n for n, p in profiles.PROFILES.items() if p.fmt == 'png4')[0]]
    clone = dataclasses.replace(subject, name='some-other-device')
    page = fake_page(0, 900, 1200)
    check(
        'renaming a profile does not move a single pixel',
        pipeline.render_page(page, subject) == pipeline.render_page(page, clone),
    )
    merged = {
        'kindle-pw-3-4',
        'kindle-pw-6-7',
        'kindle-oasis-2-3',
        'kindle-basic-1-2-3',
        'kindle-scribe-1-2',
        'kindle-colorsoft-1-2',
        'kobo-clara-hd-2e-bw',
        'kobo-libra-h2o-2',
        'kobo-elipsa',
    }
    check(
        'the generations that share a panel share a profile',
        merged <= set(profiles.PROFILES),
        f'missing {sorted(merged - set(profiles.PROFILES))}',
    )
    check(
        'and the models that only look alike kept their own',
        {'kobo-glo-hd', 'kobo-aura-one', 'kobo-forma', 'kobo-sage', 'kindle-voyage', 'kindle-oasis-1'}
        <= set(profiles.PROFILES),
    )
    check(
        'and the panels that only look alike stayed apart',
        profiles.PROFILES['kindle-pw-6-7'].panel != profiles.PROFILES['kindle-colorsoft-1-2'].panel
        and (profiles.PROFILES['kindle-pw-6-7'].width, profiles.PROFILES['kindle-pw-6-7'].height)
        == (profiles.PROFILES['kindle-colorsoft-1-2'].width, profiles.PROFILES['kindle-colorsoft-1-2'].height),
    )


def check_profile_config() -> None:
    for label, body, needle in (
        ('unknown field', 'saturaton = 1.6', 'unknown field'),
        ('width = 0', 'width = 0', 'width=0'),
        ('gamma = 0', 'gamma = 0', 'gamma=0'),
        ('fmt typo', 'fmt = "png9"', "fmt='png9'"),
        ('bad dither', 'dither = "floyd"', "dither='floyd'"),
        ('inverted levels', 'black = 250\nwhite = 10', 'black < white'),
        ('bad png level', 'png_compression = 11', 'png_compression=11'),
        ('defringe without a CFA', 'defringe = "diagonal"', 'filter array'),
        ('defringe typo', 'panel = "kaleido"\ndefringe = "diagnal"', "defringe='diagnal' is not one of"),
        ('a palette of one colour', 'palette_colours = 1', 'palette_colours=1'),
        ('a palette past 8 bits', 'palette_colours = 257', 'palette_colours=257'),
        ('a NaN gamma', 'gamma = nan', 'gamma=nan must be a finite number'),
        ('an endless saturation', 'saturation = inf', 'saturation=inf must be a finite number'),
        ('a NaN sharpening amount', 'usm_amount = nan', 'usm_amount=nan must be a finite number'),
        ('a negative endless deadband', 'descreen_deadband = -inf', 'descreen_deadband=-inf must be a finite number'),
        (
            'a NaN switch-over for auto_mono',
            'mono_chroma_threshold = nan',
            'mono_chroma_threshold=nan must be a finite',
        ),
        ('no colour layer at all', 'chroma_ratio = 0.0', 'chroma_ratio=0.0'),
        ('a colour layer too coarse to blur for', 'chroma_ratio = 0.0001', 'chroma_ratio=0.0001'),
        ('a colour layer finer than the panel', 'chroma_ratio = 1.5', 'chroma_ratio=1.5'),
        ('a negative chroma blur', 'chroma_blur = -1.0', 'chroma_blur=-1.0'),
        ('a chroma blur libvips refuses', 'chroma_blur = 2000.0', 'chroma_blur=2000.0'),
        ('a sharpening radius past the bound', 'usm_sigma = 600.0', 'usm_sigma=600.0'),
        ('negative blur radius', 'usm_sigma = -1.0', 'usm_sigma=-1.0'),
        ('zero blur radius', 'usm_sigma = 0.0', 'usm_sigma=0.0'),
        ('sharpening that blurs', 'usm_amount = -5.0', 'usm_amount=-5.0'),
        ('crop guard that never fires', 'autocrop_max_frac = 1.5', 'autocrop_max_frac=1.5'),
        ('crop guard that always fires', 'autocrop_max_frac = -0.5', 'autocrop_max_frac=-0.5'),
        ('ink threshold off the scale', 'autocrop_threshold = 300', 'autocrop_threshold=300'),
        ('negative ink threshold', 'autocrop_threshold = -20', 'autocrop_threshold=-20'),
        ('auto_mono that can never fire', 'mono_chroma_threshold = -1.0', 'mono_chroma_threshold=-1.0'),
        ('a descreen ceiling no box can hold', 'descreen_max_megapixels = 320', 'descreen_max_megapixels=320'),
        ('a quoted size', 'width = "1072"', "width='1072' must be a whole number"),
        ('a quoted number', 'upscale_max = "2.5"', "upscale_max='2.5' must be a number"),
        ('a fraction for a count', 'png_effort = 6.5', 'png_effort=6.5 must be a whole number'),
        ('a quoted switch, which would read as on', 'autocrop = "no"', "autocrop='no' must be true or false"),
        ('a number for a switch', 'autocrop = 0', 'autocrop=0 must be true or false'),
        ('a switch for a number', 'gamma = true', 'gamma=True must be a number'),
        ('a number for a name', 'fmt = 4', 'fmt=4 must be text'),
    ):
        size = ''.join(f'{k} = {v}\n' for k, v in (('width', 1072), ('height', 1448)) if f'{k} =' not in body)
        body = f'[profiles.x]\n{size}{body}\n'
        try:
            profiles._build(body, 'test.toml')
            check(f'profiles.toml {label} rejected', False, 'no error raised')
        except Exception as exc:
            said = f'{type(exc).__name__}: {exc}'
            check(f'profiles.toml {label} rejected', isinstance(exc, ValueError) and needle in str(exc), said[:72])

    body = '\n'.join(('[profiles.x]', 'width = 1072', 'height = 1448', 'usm_amount = 0.0', ''))
    for good in (2, 4, 8, 16, 17, 64, 128, 129, 256):
        ok = f'[profiles.x]{LF}width = 1072{LF}height = 1448{LF}palette_colours = {good}{LF}'
        try:
            profiles._build(ok, 'test.toml')
            check(f'palette_colours = {good} is accepted', True)
        except ValueError as exc:
            check(f'palette_colours = {good} is accepted', False, str(exc)[:56])

    for field, edge in (
        ('chroma_ratio', 0.1),
        ('chroma_ratio', 1.0),
        ('chroma_blur', 0.0),
        ('chroma_blur', 10.0),
        ('usm_sigma', 10.0),
    ):
        ok = f'[profiles.x]{LF}width = 1072{LF}height = 1448{LF}{field} = {edge}{LF}'
        try:
            profiles._build(ok, 'test.toml')
            check(f'{field} = {edge} is accepted', True)
        except ValueError as exc:
            check(f'{field} = {edge} is accepted', False, str(exc)[:56])

    whole = f'[profiles.x]{LF}width = 1072{LF}height = 1448{LF}upscale_max = 2{LF}'
    try:
        got = profiles._build(whole, 'test.toml')['x'].upscale_max
        check('a whole number is taken where a fraction may go', got == 2, f'{got!r}')
    except ValueError as exc:
        check('a whole number is taken where a fraction may go', False, str(exc)[:56])

    try:
        off = profiles._build(body, 'test.toml')
        check('usm_amount = 0 still turns sharpening off', off['x'].usm_amount == 0.0)
    except ValueError as exc:
        check('usm_amount = 0 still turns sharpening off', False, str(exc)[:64])


PASS, FAIL = [], []


def _folio_page(number: str = '123', attached: bool = False, w: int = 900, rule: str = '', gap: int = 4) -> bytes:
    h = w * 13 // 9
    a = np.full((h, w), 255, np.uint8)
    k = w / 900
    sc = lambda *v: tuple(int(x * k) for x in v)  # noqa: E731
    a[sc(60)[0] : sc(1130)[0], sc(60)[0] : sc(840)[0]] = 245
    for y0, y1, x0, x1 in ((60, 66, 60, 840), (1124, 1130, 60, 840), (60, 1130, 60, 66), (60, 1130, 834, 840)):
        y0, y1, x0, x1 = sc(y0, y1, x0, x1)
        a[y0:y1, x0:x1] = 20
    a[sc(300)[0] : sc(700)[0], sc(200)[0] : sc(640)[0]] = 90
    t = _text(number or '123')
    g = 255 - np.ndarray(buffer=t.cast('uchar').write_to_memory(), dtype=np.uint8, shape=(t.height, t.width))
    top = int(h * (1.0 - folio.BAND))
    y = top + 2 if attached else top + int(h * folio.BAND * 0.45)
    x = (w - t.width) // 2
    if number:
        a[y : y + t.height, x : x + t.width] = np.minimum(a[y : y + t.height, x : x + t.width], g)
        if attached:
            a[y - 8 : y - 2, x + 6 : x + 26] = 20
    rows, cols = np.nonzero((g < 243).any(axis=1))[0], np.nonzero((g < 243).any(axis=0))[0]
    gy0, gy1, gx0, gx1 = y + int(rows[0]), y + int(rows[-1]), x + int(cols[0]), x + int(cols[-1])
    if rule == 'above':
        a[gy0 - gap - 5 : gy0 - gap, sc(60)[0] : sc(840)[0]] = 20
    elif rule == 'below':
        a[gy1 + gap + 1 : gy1 + gap + 6, sc(60)[0] : sc(840)[0]] = 20
    elif rule == 'left':
        a[top - 30 : h, gx0 - gap - 5 : gx0 - gap] = 20
    elif rule == 'right':
        a[top - 30 : h, gx1 + gap + 1 : gx1 + gap + 6] = 20
    return pyvips.Image.new_from_memory(a.tobytes(), w, h, 1, 'uchar').pngsave_buffer()


def _paged() -> dict:
    return {n: p for n, p in profiles.PROFILES.items() if not p.reslice}


def check_strip_folio() -> None:
    off = dataclasses.replace(profiles.PROFILES['kobo-clara-hd-2e-bw'], strip_folio=False)
    on = dataclasses.replace(off, strip_folio=True)
    numbered, blank = _folio_page(), _folio_page(number='')
    attached = _folio_page(attached=True)

    def render(png: bytes, p=on) -> bytes:
        return pipeline.render_page(png, p)[0]

    def untouched(png: bytes) -> bool:
        return render(png) == render(png, off)

    def erased_as(png: bytes, without: bytes, p_on=on, p_off=off) -> bool:
        got = render(png, p_on)
        return got == render(without, p_on) and got != render(png, p_off)

    def grey(png: bytes) -> np.ndarray:
        im_ = pyvips.Image.new_from_buffer(png, '').cast('uchar')
        return np.ndarray(buffer=im_.write_to_memory(), dtype=np.uint8, shape=(im_.height, im_.width)).copy()

    def png_of(a_: np.ndarray) -> bytes:
        return pyvips.Image.new_from_memory(a_.tobytes(), a_.shape[1], a_.shape[0], 1, 'uchar').pngsave_buffer()

    def _ink(png: bytes):
        a_ = grey(png)
        return a_ < (255 - off.autocrop_threshold), *a_.shape

    paged = _paged()
    check(
        'every paged device profile strips folios',
        all(p.strip_folio for p in paged.values()),
        f'off: {[n for n, p in paged.items() if not p.strip_folio]}',
    )
    check(
        'cover profiles do not',
        not profiles.COVER.strip_folio and not profiles.COVER_COLOUR.strip_folio,
        f'cover={profiles.COVER.strip_folio} colour={profiles.COVER_COLOUR.strip_folio}',
    )
    _dev = profiles.PROFILES['kobo-clara-hd-2e-bw']
    _emb = profiles.embedded_cover_for(_dev)
    check(
        'nor the cover prepended into an archive',
        _dev.strip_folio and not _emb.strip_folio,
        f'device={_dev.strip_folio} embedded={_emb.strip_folio}',
    )
    check(
        'and lifting the cap still works alongside it',
        _emb.upscale_max == profiles.UPSCALE_MAX_CEILING,
        f'upscale_max={_emb.upscale_max}',
    )
    before_key = cache_mod.render_key('u', profiles.PROFILES['kobo-clara-hd-2e-bw'], None)
    table = profiles.PROFILES
    try:
        profiles.use_folio(False)
        check(
            'with OCR off, the pass is off for every profile, in the table everyone holds',
            not any(p.strip_folio for p in _paged().values()) and profiles.PROFILES is table,
            f'still on: {[n for n, p in profiles.PROFILES.items() if p.strip_folio]}',
        )
        check(
            'and that reaches the cache key, so no page rendered with it on is served with it off',
            cache_mod.render_key('u', profiles.PROFILES['kobo-clara-hd-2e-bw'], None) != before_key,
        )
    finally:
        profiles.use_folio(True)
    check(
        'and the table comes back',
        all(p.strip_folio for p in _paged().values()),
    )
    saved, read = dict(vars(settings_mod)), {}
    for value in ('false', ' OFF ', '0', 'no', 'true', 'yes', 'typo', ''):
        with mock.patch.dict(os.environ, {'OCR_ENABLED': value}):
            read[value] = importlib.reload(settings_mod).settings.ocr_enabled
    vars(settings_mod).update(saved)
    check(
        'OCR_ENABLED is read in settings, and only an explicit false, 0, no or off turns it off',
        [v for v, on in read.items() if not on] == ['false', ' OFF ', '0', 'no'],
        f'{read}',
    )
    code = (
        'import inksetter.app\n'
        'from inksetter.imaging import profiles\n'
        'print(sum(p.strip_folio for p in profiles.PROFILES.values()))'
    )
    started = {}
    for value in ('off', 'on'):
        r = subprocess.run(
            [sys.executable, '-c', code], env={**os.environ, 'OCR_ENABLED': value}, capture_output=True, text=True
        )
        started[value] = r.stdout.strip() or r.stderr.strip()[-200:]
    check(
        'and the app turns the pass off on every profile as it starts',
        started['off'] == '0' and started['on'] not in ('0', ''),
        f'{started}',
    )
    check('a folio-free page is untouched by the strip', untouched(blank))
    erased = render(numbered)
    check('erasing the folio changes the page', erased != render(numbered, off))
    check('a page with its folio erased renders as one that never had it', erased == render(blank))
    raw = pyvips.Image.new_from_buffer(numbered, '')
    box_off = pipeline._autocrop_box(raw, off)
    box_on = pipeline._autocrop_box(folio.strip(raw, raw, off.autocrop_threshold), off)
    check(
        'the trim box tightens once the folio is gone',
        box_on is not None and box_off is not None and box_on[3] < box_off[3],
        f'{box_off[3] if box_off else None} -> {box_on[3] if box_on else None} px tall',
    )
    check('a folio touching artwork is left alone', untouched(attached))
    check('a word in the margin is not erased', untouched(_folio_page(number='END')))
    ca = grey(_folio_page())
    band_top = int(ca.shape[0] * (1.0 - folio.BAND))
    for k in range(5):
        y = band_top + 6 + k * 14
        ca[y : y + 10, 120 + k * 90 : 134 + k * 90] = 20
    crowded_png = png_of(ca)
    crowded_ink, ch_, cw_ = _ink(crowded_png)
    seen_marks = folio._marks(crowded_ink[folio._first_row(ch_) :], ch_, cw_)
    reads = []
    real_read = folio._read

    def counting_read(luma_, mark, h_, w_):
        reads.append(mark)
        return real_read(luma_, mark, h_, w_)

    folio._read = counting_read
    try:
        out = render(crowded_png)
    finally:
        folio._read = real_read
    check(
        'a crowded band offers more marks than the reader is asked about',
        len(seen_marks) > folio.MAX_READS,
        f'{len(seen_marks)} marks, MAX_READS={folio.MAX_READS}',
    )
    check(
        'no more than MAX_READS reads, lowest mark first',
        len(reads) <= folio.MAX_READS and reads and reads[0][3] == max(m[3] for m in seen_marks),
        f'{len(reads)} reads',
    )
    check(
        'and the folio is still erased despite the decoys',
        out != render(crowded_png, off),
    )
    _seen: list = []
    _real_marks = folio._marks

    def _capturing_marks(ink, h_, w_, *lines):
        _seen.append(ink)
        return _real_marks(ink, h_, w_, *lines)

    folio._marks = _capturing_marks
    _pa = grey(numbered)
    try:
        for _thr in (0, 1, 11, 12, 13, 254):
            _seen.clear()
            folio.strip(pyvips.Image.new_from_buffer(numbered, ''), pyvips.Image.new_from_buffer(numbered, ''), _thr)
            _want = ((255 - _pa.astype(np.int16)) > _thr)[folio._first_row(_pa.shape[0]) :]
            if not (_seen and np.array_equal(_seen[0], _want)):
                break
        else:
            _thr = None
        check('the gate thresholds exactly as (255 - a) > threshold did', _thr is None, f'differs at threshold={_thr}')
    finally:
        folio._marks = _real_marks
    searched: list = []
    with (
        mock.patch.object(folio, '_engine_failed', True),
        mock.patch.object(folio, '_marks', lambda *a: searched.append(a) or []),
    ):
        _page = pyvips.Image.new_from_buffer(numbered, '')
        folio.strip(_page, _page, off.autocrop_threshold)
    check('with no reader to ask, folio does not search the page for marks', not searched, f'{len(searched)}')

    _wide_png = _folio_page(w=2400)
    _widths: list = []
    _real_engine = folio._reader()

    def _measuring_engine(img, **kw):
        if kw.get('use_det') is False:
            return [['1', 1.0]], 0.0
        _widths.append(img.shape[1])
        return _real_engine(img, **kw)

    folio._engine = _measuring_engine
    try:
        pipeline.render_page(_wide_png, on)
    finally:
        folio._engine = _real_engine
    check(
        'the detector is handed a narrow strip, not a fifth of the page',
        _widths and max(_widths) <= 480,
        f'crop {max(_widths) if _widths else 0} px wide from a 2400 px page, {len(_widths)} detector read(s)',
    )

    ink3, h3, w3 = _ink(_folio_page(number='123'))
    marks = folio._marks(ink3[folio._first_row(h3) :], h3, w3)
    check('a three-digit folio is offered to the reader as one mark', len(marks) == 1, f'{len(marks)} marks')

    fw, fh = 900, 1300
    jx, jy = max(1, int(fw * folio.JOIN_X)), max(1, int(fh * folio.JOIN_Y))

    def dots(across: int, down: int) -> int:
        ink = np.zeros((fh, fw), bool)
        y, x = fh - 70, fw // 2
        ink[y : y + 8, x : x + 4] = True
        if across:
            ink[y : y + 8, x + 4 + across : x + 8 + across] = True
        else:
            ink[y + 8 + down : y + 16 + down, x : x + 4] = True
        return len(folio._marks(ink[folio._first_row(fh) :], fh, fw))

    joins = {
        'across': (dots(2 * jx, 0), dots(2 * jx + 1, 0)),
        'down': (dots(0, 2 * jy), dots(0, 2 * jy + 1)),
    }
    check(
        'two dots whose JOIN_X and JOIN_Y growth meets are one mark, a pixel further they are two, both ways',
        all(v == (1, 2) for v in joins.values()),
        f'marks at the limit and one past it: {joins}',
    )
    a = grey(_folio_page(number=''))
    a[1250:1268, 430:448] = 20
    check('an isolated blob that reads as nothing is not erased', untouched(png_of(a)))

    rng = np.random.default_rng(5)
    runs_wrong = []
    for _ in range(300):
        m = rng.random((int(rng.integers(1, 7)), int(rng.integers(1, 30)))) < rng.random()
        length = int(rng.integers(1, 33))
        want = np.zeros_like(m)
        for r, row in enumerate(m):
            start = None
            for c, v in enumerate([*row, False]):
                if v and start is None:
                    start = c
                elif not v and start is not None:
                    want[r, start:c] = c - start >= length
                    start = None
        if not np.array_equal(folio._long_runs(m, length), want):
            runs_wrong.append((m.shape, length))
    check(
        'the ruler takes exactly the pixels lying in a straight run at least as long as asked',
        not runs_wrong,
        f'{len(runs_wrong)} of 300 masks wrong, first {runs_wrong[:1]}',
    )

    ruled = {r: (_folio_page(rule=r), _folio_page(number='', rule=r)) for r in ('above', 'below', 'left', 'right')}
    unruled = {}
    for r, (png, _b) in ruled.items():
        ink_, h_, w_ = _ink(png)
        rows_ = ink_[folio._first_row(h_) :]
        unruled[r] = len(folio._marks(rows_, h_, w_, np.zeros_like(rows_)))
    check(
        'a border that close joins the folio, or crowds its halo, unless the ruler takes it out',
        not any(unruled.values()),
        f'marks found with no line left out: {unruled}',
    )
    tucked = {r: erased_as(n, b) for r, (n, b) in ruled.items()}
    check(
        'a folio tucked against a panel border on any side is erased and the border kept whole',
        all(tucked.values()),
        f'erased, and renders as the unnumbered page: {tucked}',
    )

    left_alone, taken = {}, {}
    for r in ('above', 'below', 'left', 'right'):
        at_line, one_off = _folio_page(rule=r, gap=0), _folio_page(rule=r, gap=1)
        left_alone[r] = untouched(at_line)
        taken[r] = not untouched(one_off)
    check(
        'a mark touching a border is art cut loose from it and left alone; one clear row away it is a folio',
        all(left_alone.values()) and all(taken.values()),
        f'touching left alone: {left_alone}, a row away erased: {taken}',
    )

    bh_, bw_ = 1300, 900
    border_y = bh_ - 40

    def _bordered(attached: int, folio_there: bool = True, slivers: bool = False) -> int:
        ink_ = np.zeros((bh_, bw_), bool)
        ink_[border_y - 4 : border_y, 100:800] = True
        ink_[bh_ - 300 : border_y, 100:104] = True
        for x in range(300, 340, 6):
            ink_[border_y : border_y + attached, x : x + 3] = True
        if folio_there:
            ink_[border_y + 4 : border_y + 26, 310:330] = True
        if slivers:
            for y in range(border_y - 25, border_y - 5, 8):
                ink_[y : y + 5, 104] = True
            for x in range(104, 150, 8):
                ink_[border_y, x : x + 5] = True
            ink_[border_y + 3 : border_y + 5, 120:122] = True
        return len(folio._marks(ink_[folio._first_row(bh_) :], bh_, bw_))

    check(
        'specks hanging a pixel off a border do not cost the folio they join, two pixels are art',
        _bordered(1) == 1 and _bordered(2) == 0,
        f'marks with one-pixel specks {_bordered(1)}, with two-pixel {_bordered(2)}',
    )
    check(
        'slivers hugging a panel corner, with nothing speck-sized clear of the border, are not offered to the reader',
        _bordered(0, folio_there=False, slivers=True) == 0,
        f'{_bordered(0, folio_there=False, slivers=True)} marks',
    )
    sa = grey(_folio_page(rule='above', gap=4))
    line_rows = np.nonzero((sa[:, 60:840] < 128).all(axis=1))[0]
    under = int(line_rows[line_rows > sa.shape[0] * (1 - folio.BAND) - 20][-1]) + 1
    for x in range(420, 480, 9):
        sa[under, x : x + 3] = 20
    check(
        'and that folio is erased, specks with it, and the border kept whole',
        erased_as(png_of(sa), _folio_page(number='', rule='above', gap=4)),
    )

    def _eight(white: bool, number: str = '8') -> np.ndarray:
        a_ = np.full((bh_, bw_), 255, np.uint8)
        a_[60:1100, 60:840] = 245
        a_[300:700, 200:640] = 90
        if white:
            a_[bh_ - 120 :, :] = 0
        if number:
            t = _text(number, dpi=480, bold=True)
            g_ = np.ndarray(buffer=t.cast('uchar').write_to_memory(), dtype=np.uint8, shape=(t.height, t.width))
            y_, x_ = bh_ - 10 - t.height, (bw_ - t.width) // 2
            region = a_[y_ : y_ + t.height, x_ : x_ + t.width]
            region[:] = np.maximum(region, g_) if white else np.minimum(region, 255 - g_)
        return a_

    def _block_eight(number: bool = True) -> np.ndarray:
        a_ = _eight(False, '')
        if number:
            top_ = bh_ - 80
            a_[top_ : top_ + 62, 430:470] = 0
            a_[top_ + 10 : top_ + 26, 440:460] = 255
            a_[top_ + 34 : top_ + 50, 440:460] = 255
        return a_

    counters = {}
    with mock.patch.object(folio, '_read', lambda _luma, m, _h, _w: m):
        for name, a_, blank_ in (
            ('white on black', _eight(True), _eight(True, '')),
            ('black on white', _eight(False), _eight(False, '')),
            ('hard-edged, strokes wider than the halo', _block_eight(), _block_eight(False)),
        ):
            im_ = pyvips.Image.new_from_memory(a_.tobytes(), bw_, bh_, 1, 'uchar')
            out_ = folio.strip(im_, im_, off.autocrop_threshold)
            counters[name] = np.array_equal(
                np.ndarray(buffer=out_.write_to_memory(), dtype=np.uint8, shape=(bh_, bw_)), blank_
            )
    check(
        'the counters of an 8 are not a folio: offered whatever it is shown, the pass erases the digit and no more',
        all(counters.values()),
        f'comes out as the page without it: {counters}',
    )

    def _white_folio(number: str = '123', ground=(0, 0, 0), stripes=None) -> bytes:
        wh, ww = 1300, 900
        a_ = np.full((wh, ww, 3), 255, np.uint8)
        a_[60:1100, 60:840] = 245
        a_[300:700, 200:640] = 90
        a_[wh - 110 :, :] = ground
        if stripes is not None:
            a_[wh - 110 :: 2, :] = stripes
        t = _text('123')
        g_ = np.ndarray(buffer=t.cast('uchar').write_to_memory(), dtype=np.uint8, shape=(t.height, t.width))
        y_, x_ = wh - 70, (ww - t.width) // 2
        if number:
            region = a_[y_ : y_ + t.height, x_ : x_ + t.width]
            region[:] = np.maximum(region, g_[:, :, None])
        return pyvips.Image.new_from_memory(a_.tobytes(), ww, wh, 3, 'uchar').pngsave_buffer()

    on_colour = dataclasses.replace(profiles.PROFILES['kindle-colorsoft-1-2'], strip_folio=True)
    off_colour = dataclasses.replace(on_colour, strip_folio=False)
    white_cases = {
        'black': (_white_folio(), _white_folio(number=''), on, off),
        'dark blue, in colour': (
            _white_folio(ground=(20, 24, 70)),
            _white_folio(number='', ground=(20, 24, 70)),
            on_colour,
            off_colour,
        ),
    }
    whites = {k: erased_as(n, b, p_on, p_off) for k, (n, b, p_on, p_off) in white_cases.items()}
    check(
        'a white folio on dark ground is erased with the colour around it',
        all(whites.values()),
        f'renders as the page without it: {whites}',
    )
    on_grey = _white_folio(ground=(110, 110, 110))
    on_stripes = _white_folio(stripes=(110, 110, 110))
    check(
        'but a white mark on grey is art and left alone, and so is one on ground only half black',
        untouched(on_grey) and untouched(on_stripes),
    )

    def _edged(number: str) -> bytes:
        a_ = grey(_folio_page(number=number))
        h_, w_ = a_.shape
        for y0_ in (h_ - 34, h_ - 12):
            a_[y0_ : y0_ + 10, :14] = 20
            a_[y0_ : y0_ + 10, w_ - 14 :] = 20
        for x0_ in (200, 650):
            a_[h_ - 12 :, x0_ : x0_ + 14] = 20
        return png_of(a_)

    edged, edged_blank = _edged('123'), _edged('')
    ink_, h_, w_ = _ink(edged)
    found = folio._marks(ink_[folio._first_row(h_) :], h_, w_)
    folio_bottom = max(m[3] for m in found if 0 < m[0] and m[2] < w_ - 1 and m[3] < h_ - 1)
    per_edge = {
        'left': sum(m[0] == 0 and m[3] > folio_bottom for m in found),
        'right': sum(m[2] == w_ - 1 and m[3] > folio_bottom for m in found),
        'bottom': sum(m[3] == h_ - 1 for m in found),
    }
    check(
        'each edge of the page holds more marks below the folio than the reader is asked about',
        all(n >= folio.MAX_READS for n in per_edge.values()),
        f'{per_edge}, MAX_READS={folio.MAX_READS}',
    )
    check(
        'marks on the page edge are read after the rest, so art running off the page does not crowd the folio out',
        erased_as(edged, edged_blank),
    )

    def _fake(line=('123', 1.0), found=('123', 1.0), calls=None):
        def engine(img, use_det=True, **_kw):
            if calls is not None:
                calls.append('line' if use_det is False else 'detector')
            if use_det is False:
                return ([list(line)] if line else None), 0.0
            ih, iw = img.shape[:2]
            return ([[[[0, 0], [iw, 0], [iw, ih], [0, ih]], found[0], found[1]]] if found else None), 0.0

        return engine

    held_engine = folio._reader()

    def _erases(engine, png: bytes = numbered) -> bool:
        folio._engine = engine
        try:
            raw = pyvips.Image.new_from_buffer(png, '')
            return folio.strip(raw, raw, off.autocrop_threshold) is not raw
        finally:
            folio._engine = held_engine

    hair = float(np.nextafter(folio.MIN_SCORE, 0))
    taken = {
        'at': _erases(_fake(line=('123', 0.5), found=('123', folio.MIN_SCORE))),
        'under': _erases(_fake(line=('123', 0.5), found=('123', hair))),
    }
    check(
        'a read the detector is MIN_SCORE sure of is taken, and one a hair less sure is not',
        taken == {'at': True, 'under': False},
        f'{taken}',
    )
    lone = {digit: _erases(_fake(line=(digit, 1.0), found=(digit, 1.0))) for digit in ('0', '7')}
    check(
        'a folio-shaped mark reading as a lone zero is refused, however sure the read, where another digit is taken',
        lone == {'0': False, '7': True},
        f'{lone}',
    )
    line_hair = float(np.nextafter(folio.LINE_SCORE, 0))
    routes = {}
    for name, line in (
        ('two digits at LINE_SCORE', ('12', folio.LINE_SCORE)),
        ('a hair under', ('12', line_hair)),
        ('one digit', ('7', 1.0)),
        ('digits in other text', ('12a', 1.0)),
        ('no digit', ('ab', 1.0)),
        ('nothing', None),
    ):
        calls = []
        erased = _erases(_fake(line=line, found=None, calls=calls))
        routes[name] = (erased, 'detector' in calls)
    check(
        'a mark read off as one line of two digits or more, LINE_SCORE sure, is erased without the detector',
        routes['two digits at LINE_SCORE'] == (True, False),
        f'{routes}',
    )
    check(
        'any other line read with a digit in it goes to the detector, and one with none is not a folio',
        routes['a hair under'] == (False, True)
        and routes['one digit'] == (False, True)
        and routes['digits in other text'] == (False, True)
        and routes['no digit'] == (False, False)
        and routes['nothing'] == (False, False),
        f'{routes}',
    )

    def _vertical(ratio_over: bool) -> bytes:
        a_ = grey(_folio_page(number=''))
        h_, w_ = a_.shape
        mw_ = 8
        mh_ = int(mw_ * folio.TALL) + (1 if ratio_over else 0)
        y_ = h_ - 20 - mh_
        a_[y_ : y_ + mh_, w_ // 2 : w_ // 2 + mw_] = 20
        return png_of(a_)

    tall = {}
    for over in (False, True):
        calls = []
        _erases(_fake(line=('12', 1.0), found=None, calls=calls), _vertical(over))
        tall['past TALL' if over else 'at TALL'] = calls[:1]
    check(
        'a mark more than TALL times taller than wide may be set vertically, so only the detector reads it',
        tall == {'at TALL': ['line'], 'past TALL': ['detector']},
        f'first call: {tall}',
    )


def _decoded(token: str) -> tuple[str, str | None]:
    try:
        return rewrite.decode_parts(token)
    except rewrite.TokenError:
        return '', None


async def check_malformed_input(c) -> None:
    up = 'http://127.0.0.1:8899'
    ctx = rewrite.Ctx(profile='kobo-clara-hd-2e-bw', public_base='http://proxy.test', base_url=f'{up}/opds/v1.2/x')
    try:
        out = rewrite.rewrite(BROKEN_HREF_FEED.encode(), ctx, None).decode()
        got = 'rewritten'
    except Exception as exc:
        out, got = '', type(exc).__name__
    check('a feed with one malformed href is still rewritten', got == 'rewritten', got)
    check('the malformed href is dropped, not passed through', '[broken' not in out and 'href=""' in out)
    check('and the rest of the feed is rewritten as usual', '/kobo-clara-hd-2e-bw/dl/' in out and up not in out)

    doc = {'links': [{'rel': 'self', 'href': '/opds/v2/catalog', 'type': 1}]}
    try:
        out = json.loads(rewrite.rewrite(json.dumps(doc).encode(), ctx, None))
        got = out['links'][0]['href']
    except Exception as exc:
        got = type(exc).__name__
    check(
        'an OPDS 2 link whose type is not a string is rewritten as if it had none', got.startswith('http://proxy'), got
    )

    check('host_key answers a malformed URL rather than raising', _host_key_of('http://[x/y') == '')
    url, jacket = rewrite.decode_parts(encode_token(f'{up}/opds/v1.2/books/7/file', BROKEN_URL))
    check(
        'a token whose cover is malformed keeps its URL and drops the cover', url.endswith('/file') and jacket is None
    )

    for label, bad in (
        ('a malformed host', BROKEN_URL),
        ('a NUL byte', f'{up}/opds/v1.2/a\x00b'),
        ('a scheme other than http', 'ftp://127.0.0.1/x'),
    ):
        for route in ('f', 'p', 'img', 'dl'):
            r = await _get(c, f'/kobo-clara-hd-2e-bw/{route}/{encode_token(bad)}')
            check(
                f'a token for {label} is refused as 400 on /{route}/',
                r.status_code == 400,
                f'status={r.status_code} {r.text[:60]}',
            )

    for label, path, want in (
        ('a feed with a malformed href', f'/kobo-clara-hd-2e-bw/f/{encode_token(up + "/opds/v1.2/badhref")}', 200),
        ('a malformed search template', f'/kobo-clara-hd-2e-bw/bs/{encode_token(up + "/opds/v1.2/badosd")}?q=x', 502),
    ):
        r = await _get(c, path)
        check(f'{label} is answered {want}, not 500', r.status_code == want, f'status={r.status_code} {r.text[:60]}')
        check(f'and {label} leaks nothing upstream', '[broken' not in r.text and up not in r.text)


async def check_epub(c) -> None:
    strict, loose = EPUBS['strict'][0], EPUBS['loose'][0]
    for kind, body in EPUBS.items():
        moved = zipfile.ZipFile(
            io.BytesIO(b''.join(cbz.repack_iter(io.BytesIO(body[0]), profiles.PROFILES['kobo-clara-hd-2e-bw'], 1)))
        ).namelist()
        check(f'premise: repacking the {kind} EPUB would move its image', 'OEBPS/images/p1.jpg' not in moved)
    check('premise: only the strict EPUB opens with the mimetype entry', strict[30:38] == b'mimetype' != loose[30:38])

    for how in ('ranged', 'whole'):
        for kind, found in (('strict', 'by its content alone'), ('loose', 'by its type alone')):
            body, media = EPUBS[kind]
            tok = encode_token(f'http://127.0.0.1:8899/opds/v1.2/epub/{how}/{kind}')
            r = await c.get(f'/kobo-clara-hd-2e-bw/dl/{tok}')
            check(
                f'an EPUB found {found} is delivered untouched ({how})',
                r.status_code == 200 and r.content == body,
                f'status={r.status_code} {len(r.content)} bytes of {len(body)}',
            )
            check(
                f'and keeps its own type ({how}, {kind})',
                r.headers.get('content-type', '').startswith(media),
                r.headers.get('content-type', ''),
            )


async def check_fail_closed(c) -> None:
    import logging as _logging
    from inksetter import kavita

    up = 'http://127.0.0.1:8899'
    wide_key = SEAL_KEY.encode('utf-16-le')
    with _catalog(kavita, f'{up}/api/opds/{SEAL_KEY}'):

        def odd(shape: str) -> str:
            return encode_token(f'{up}/api/opds/{SEAL_KEY}/odd/{shape}')

        r = await _get(c, f'/kobo-clara-hd-2e-bw/f/{odd("html")}')
        check(
            'a feed labelled text/html is still rewritten, key and all',
            r.status_code == 200 and SEAL_KEY not in r.text and '/kobo-clara-hd-2e-bw/' in r.text,
            f'{r.status_code} {r.text[:60]}',
        )
        r = await _get(c, f'/kobo-clara-hd-2e-bw/f/{odd("utf16")}')
        body = getattr(r, 'content', b'')
        text = body.decode('utf-8', 'replace')
        check(
            'a UTF-16 feed is rewritten, key and all',
            r.status_code == 200 and SEAL_KEY not in text and wide_key not in body and '/kobo-clara-hd-2e-bw/' in text,
            f'{r.status_code} {text[:60]}',
        )
        r = await _get(c, f'/kobo-clara-hd-2e-bw/f/{odd("broken")}')
        check(
            'a keyed feed that will not parse is refused, not passed through',
            r.status_code == 502 and SEAL_KEY not in r.text,
            f'{r.status_code} {r.text[:60]}',
        )
        r = await _get(c, f'/kobo-clara-hd-2e-bw/dl/{odd("utf16-json")}')
        check(
            'a download of a UTF-16 JSON feed is refused too',
            r.status_code == 502 and wide_key not in getattr(r, 'content', b''),
            f'{r.status_code}',
        )
        r = await _get(c, f'/kobo-clara-hd-2e-bw/f/{odd("very-deep")}')
        check('JSON too deep even to parse is a 502, not a crash', r.status_code == 502, f'{r.status_code}')

        ctx = rewrite.Ctx('kobo-clara-hd-2e-bw', 'http://proxy.test', f'{up}/')
        plain = '<<no key here'.encode('utf-16')
        check('premise: a keyless body that will not parse passes through', rewrite.rewrite(plain, ctx, None) == plain)
        try:
            rewrite.rewrite(f'<<{SEAL_KEY}'.encode('utf-16'), ctx, None)
            got = 'passed through'
        except rewrite.FeedError:
            got = 'FeedError'
        check('a UTF-16 body holding the key that will not parse is refused', got == 'FeedError', got)

    for tpl, want in (
        ('http://u/s{?searchTerms?}', 'http://u/s?searchTerms=a%20b'),
        ('http://u/s{?query*}', 'http://u/s?query=a%20b'),
        ('http://u/s/{searchTerms:40}', 'http://u/s/a%20b'),
    ):
        got = rewrite.fill_search(tpl, 'a b')
        check(f'a search variable written {tpl[tpl.index("{") :]} is filled', got == want, got)
    for tpl, want in (
        ('http://u/s/{searchTerms:3}', 'http://u/s/abc'),
        ('http://u/s{?query:2}', 'http://u/s?query=ab'),
    ):
        got = rewrite.fill_search(tpl, 'abcdef')
        check(f'a prefix modifier {tpl[tpl.index("{") :]} keeps only that many characters', got == want, got)
    for tpl, want in (
        ('http://u/s/{searchTerms:0}', 'http://u/s/abcdef'),
        ('http://u/s/{searchTerms:10000}', 'http://u/s/abcdef'),
        ('http://u/s/{searchTerms,query}', 'http://u/s/abcdef,abcdef'),
    ):
        got = rewrite.fill_search(tpl, 'abcdef')
        check(f'{tpl[tpl.index("{") :]} expands as RFC 6570 says', got == want, got)

    with tempfile.TemporaryDirectory() as d:
        dc = cache_mod.DiskCache(pathlib.Path(d), 150)
        keys = [f'{i:02d}' + 'a' * 62 for i in range(3)]
        for i, k in enumerate(keys):
            dc.put(k, b'x' * 100, 'image/png')
            os.utime(dc._paths(k)[0], (1000 + i, 1000 + i))
        stuck = dc._paths(keys[0])[0]
        real_unlink = pathlib.Path.unlink

        def unlink(self, *a, **kw):
            if self == stuck:
                raise PermissionError('in use')
            return real_unlink(self, *a, **kw)

        try:
            with mock.patch.object(pathlib.Path, 'unlink', unlink):
                dc._trim()
            escaped = ''
        except OSError as exc:
            escaped = type(exc).__name__
        check('a cache trim carries on past a file it cannot delete', not escaped, escaped)
        check('and leaves that entry whole, type and all', dc.get(keys[0]) is not None)
        check('premise: the trim still freed what it could', not dc._paths(keys[1])[0].exists())

    with tempfile.TemporaryDirectory() as d:
        dc = cache_mod.DiskCache(pathlib.Path(d), 150)
        for i in range(3):
            dc.put(f'{i:02d}' + 'b' * 62, b'x' * 100, 'image/png')
        trims = []
        real_trim = dc._trim

        def counted():
            trims.append(1)
            return real_trim()

        mine, real_unlink = pathlib.Path(d), pathlib.Path.unlink

        def refuse(self, *a, **kw):
            if mine in self.parents:
                raise PermissionError('in use')
            return real_unlink(self, *a, **kw)

        with mock.patch.object(dc, '_trim', counted), mock.patch.object(pathlib.Path, 'unlink', refuse):
            await dc.maybe_trim()
            over = dc._size
            await dc.maybe_trim()
        check('premise: a trim that can delete nothing stays over the cap', over is not None and over > dc.max_bytes)
        check('and it is not retried on the very next miss', len(trims) == 1, f'{len(trims)} trims')

    page = (pyvips.Image.black(200, 200) + 255).cast('uchar')
    records = []

    class _Grab(_logging.Handler):
        def emit(self, record):
            records.append(record)

    def boom(*_a, **_k):
        raise RuntimeError('engine fell over')

    grab = _Grab(level=_logging.DEBUG)
    folio.log.addHandler(grab)
    try:
        with (
            mock.patch.object(folio, '_ruled', boom),
            mock.patch.object(folio, '_engine_failed', False),
            mock.patch.object(folio, '_pass_warned', False),
            mock.patch.object(folio.log, 'propagate', False),
        ):
            try:
                outs, escaped = [folio.strip(page, page, 12) for _ in range(2)], ''
            except Exception as exc:
                outs, escaped = [], type(exc).__name__
    finally:
        folio.log.removeHandler(grab)
    check('a folio pass that raises ships the page as it was', not escaped and all(o is page for o in outs), escaped)
    warned = [r for r in records if r.levelno == _logging.WARNING]
    check('and says so once, not on every page', len(warned) == 1, f'{len(warned)} warnings')

    def broken(*_a, **_k):
        raise IndexError('numpy fell over')

    with (
        mock.patch.object(pipeline, '_render_page', broken),
        mock.patch.object(pipeline, '_RENDER_FAILURES', set()),
        mock.patch.object(pipeline.log, 'warning') as warn,
    ):
        for _ in range(2):
            try:
                pipeline.render_page(b'x', profiles.PROFILES['kobo-clara-hd-2e-bw'])
                got = 'returned'
            except pipeline.UnreadableImage:
                got = 'UnreadableImage'
            except Exception as exc:
                got = type(exc).__name__
    check('a render that fails outside libvips is an unreadable page, not a crash', got == 'UnreadableImage', got)
    traced = [bool(call.kwargs.get('exc_info')) for call in warn.call_args_list]
    check('and the same failure again logs a line, not another traceback', traced == [True, False], f'{traced}')

    page_url = encode_token('http://127.0.0.1:8899/opds/v1.2/books/7/pages/7')
    with mock.patch.object(pipeline, '_render_page', broken), mock.patch.object(pipeline.log, 'warning'):
        r = await _get(c, f'/kobo-clara-hd-2e-bw/pf/{page_url}', params={'maxWidth': 613})
    check(
        'and the route blames Inksetter for it, not the upstream',
        r.status_code == 502 and 'upstream' not in r.text and 'Inksetter' in r.text,
        f'{r.status_code} {r.text[:80]}',
    )

    records.clear()
    grab = _Grab(level=_logging.DEBUG)
    cbz.log.addHandler(grab)
    try:
        with mock.patch.object(cbz.log, 'propagate', False):
            for exc in (pipeline.RenderFailed('ours'), RuntimeError('other')):

                def fails(exc=exc):
                    raise exc

                cbz._emit_rendered(cbz._Zip(), ('page', 1, 'p1.jpg', b'x'), 4, fails)
    finally:
        cbz.log.removeHandler(grab)
    traced = [bool(r.exc_info) for r in records if r.levelno == _logging.WARNING]
    check(
        'a download logs the traceback of a render failure once, not again beside render_page',
        traced == [False, True],
        f'{traced}',
    )

    code = 'from inksetter.settings import settings; print(settings.cache_dir); print(settings.spool_dir)'

    def dirs(**env) -> list[str]:
        e = {k: v for k, v in os.environ.items() if k not in ('CACHE_DIR', 'SPOOL_DIR')} | env
        r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=os.getcwd(), env=e)
        return r.stdout.strip().splitlines()

    unset, empty = dirs(), dirs(CACHE_DIR='')
    check(
        'an empty CACHE_DIR is unset, not the working directory',
        len(unset) == 2 and '.' not in unset and empty == unset,
        f'{empty} against {unset}',
    )

    pf = cache_mod.Prefetcher()
    runs = []

    async def job():
        await asyncio.sleep(0)
        runs.append(1)

    pf.spawn(job(), 'k')
    pf.spawn(job(), 'k')
    await asyncio.gather(*pf._tasks)
    await asyncio.sleep(0)
    check('a prefetch in flight is not started twice', len(runs) == 1, f'{len(runs)} runs')
    pf.spawn(job(), 'k')
    await asyncio.gather(*pf._tasks)
    check('a finished prefetch can be asked for again', len(runs) == 2, f'{len(runs)} runs')


def _raw_token(token: str) -> str:
    return base64.urlsafe_b64decode(token + '=' * (-len(token) % 4)).decode('utf-8', 'replace')


async def check_security(c) -> None:
    from inksetter import kavita

    up = 'http://127.0.0.1:8899'
    with _catalog(kavita, f'{up}/api/opds/{SEAL_KEY}'):
        check('premise: the catalog carries a Kavita key', kavita.api_key() == SEAL_KEY)
        start = encode_token(f'{up}/api/opds/{SEAL_KEY}/feed')
        check('a token does not carry the upstream key', SEAL_KEY not in _raw_token(start), _raw_token(start))
        check(
            'and decodes back to the URL it was made from',
            rewrite.decode_token(start) == f'{up}/api/opds/{SEAL_KEY}/feed',
        )
        r = await c.get(f'/kobo-clara-hd-2e-bw/f/{start}')
        check('a feed behind the key is served through a sealed token', r.status_code == 200, f'status={r.status_code}')
        tokens = re.findall(r'/kobo-clara-hd-2e-bw/\w+/([\w-]+)', r.text)
        check('premise: the rewritten feed is full of tokens', len(tokens) >= 5, f'{len(tokens)}')
        leaked = [t for t in tokens if SEAL_KEY in _raw_token(t)]
        check('no link, icon or token in the feed carries the key', SEAL_KEY not in r.text and not leaked, f'{leaked}')
        shelf = next((t for t in tokens if 'shelf=1' in rewrite.decode_token(t)), '')
        r = await c.get(f'/kobo-clara-hd-2e-bw/f/{shelf}')
        check('and following a link still reaches the keyed upstream', r.status_code == 200, f'status={r.status_code}')
        old = base64.urlsafe_b64encode(f'{up}/api/opds/{SEAL_KEY}/feed'.encode()).decode().rstrip('=')
        r = await c.get(f'/kobo-clara-hd-2e-bw/f/{old}')
        check('a token issued before sealing still works', r.status_code == 200, f'status={r.status_code}')

        cover = f'{up}/api/opds/{SEAL_KEY}/image?seriesId=1&apiKey={SEAL_KEY}'
        try:
            back = rewrite.decode_token(encode_token(cover))
        except rewrite.TokenError as exc:
            back = f'refused: {exc}'
        check(
            'the key goes back into a path after /api/opds/ and into an apiKey parameter, where Kavita puts it',
            back == cover,
            back,
        )

        def crafted(raw: str) -> str:
            return base64.urlsafe_b64encode(raw.encode()).decode().rstrip('=')

        def shows_key(r) -> bool:
            seen = f'{r.text} {dict(r.headers)}'.lower()
            return SEAL_KEY.lower() in seen

        r = await c.get(f'/kobo-clara-hd-2e-bw/f/{encode_token(f"{up}/opds/v1.2/series?search=echo-me")}')
        check('premise: the upstream echoes a search term into its feed', 'hits:echo-me' in r.text)
        bait = {
            'as the host': crafted('http://~key~/'),
            'in the user part': crafted('http://~key~@127.0.0.1:8899/api/opds/~key~/feed'),
            'in a search the upstream echoes': crafted(f'{up}/opds/v1.2/series?search=~key~'),
            'in a path of its own': crafted(f'{up}/opds/~key~/feed'),
            'glued to a host-like tail': crafted(f'{up}/api/opds/~key~.example/feed'),
            'after a host named like the API path': crafted('http://api/opds/~key~/feed'),
        }
        routes = ('f', 's', 'osd', 'b', 'bs', 'p', 'pf', 'img', 'dl')
        for where, tok in bait.items():
            got = []
            for route in routes:
                r = await _get(c, f'/kobo-clara-hd-2e-bw/{route}/{tok}', params={'q': 'x'})
                got.append((route, r.status_code, shows_key(r)))
            r = await _get(c, f'/kobo-clara-hd-2e-bw/p/{tok}/api/opds/inksetter/image', params={'page': '1'})
            got.append(('p, Kavita-shaped', r.status_code, shows_key(r)))
            check(
                f'a token with the key marker {where} is refused on every route, and none shows the key',
                all(status == 400 and not shown for _, status, shown in got),
                f'{[g for g in got if g[1] != 400 or g[2]]}',
            )

        with mock.patch.object(rewrite, '_unseal', lambda url, secret: url.replace('~key~', secret)):
            r = await _get(c, f'/kobo-clara-hd-2e-bw/f/{bait["as the host"]}')
            page = await _get(c, f'/kobo-clara-hd-2e-bw/f/{bait["as the host"]}', headers={'accept': 'text/html'})
        check(
            'premise: with the key put back anywhere, the host error would name it, lower-cased',
            r.status_code == 403 and 'host not allowed: …' in r.text,
            f'status={r.status_code} {r.text[:60]}',
        )
        check(
            'even then no error answer carries the key, in JSON or as a page, in any case',
            not shows_key(r) and not shows_key(page),
            f'{r.text[:80]} / {page.status_code}',
        )

        b = await c.get(f'/kobo-clara-hd-2e-bw/b/{start}')
        crumbs = re.findall(r'[?&](?:amp;)?t=([\w-]+)', b.text)
        inside = [_raw_token(t) for t in re.findall(r'/kobo-clara-hd-2e-bw/\w+/([\w-]+)', b.text)]
        check('premise: the browse page links through tokens', b.status_code == 200 and len(inside) >= 2)
        check(
            'the browse page carries no key, in its text, its links or its trail',
            SEAL_KEY not in b.text
            and not any(SEAL_KEY in x for x in inside)
            and not any(SEAL_KEY in _raw_token(t) for t in crumbs),
        )

        for label, route in (
            ('a download', '/kobo-clara-hd-2e-bw/dl'),
            ('a raw page', '/passthrough/p'),
            ('a raw image', '/passthrough/img'),
        ):
            r = await _get(c, f'{route}/{start}')
            check(f'{label} of the keyed feed is refused, not passed through', r.status_code == 502, f'{r.status_code}')
            check(f'and {label} refused carries no key', SEAL_KEY not in r.text, r.text[:80])
        check('premise: the long JSON feed has no link in its first 4 KB', LONG_JSON.index('"href"') > 4096)
        r = await _get(c, f'/kobo-clara-hd-2e-bw/dl/{encode_token(f"{up}/opds/v1.2/long-json")}')
        check(
            'a download of a JSON feed whose first link lies past its first 4 KB is refused too',
            r.status_code == 502 and SEAL_KEY not in r.text,
            f'{r.status_code} {r.text[:60]}',
        )
        r = await _get(c, f'/kobo-clara-hd-2e-bw/osd/{start}')
        check(
            'the search-description route rewrites a feed it is pointed at, key and all',
            r.status_code == 200 and SEAL_KEY not in r.text and '/kobo-clara-hd-2e-bw/' in r.text,
            f'status={r.status_code} {r.text[:80]}',
        )

    for label, body, want in (
        ('an Atom feed', b'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"/>', True),
        ('an Atom entry under a prefix', b'<a:entry xmlns:a="http://www.w3.org/2005/Atom"/>', True),
        ('a search description behind a BOM and a comment', b'\xef\xbb\xbf<!-- x --><OpenSearchDescription/>', True),
        ('JSON with links in it', b'{"links": [{"href": "/x"}]}', True),
        ('a JSON array with links in it', b'[{"href": "/x"}]', True),
        ('an XHTML chapter', b'<?xml version="1.0"?><!DOCTYPE html><html><body>one</body></html>', False),
        ('JSON without a link', b'{"positions": [1, 2]}', False),
        ('a JPEG', b'\xff\xd8\xff\xe0', False),
    ):
        check(f'{label} is {"" if want else "not "}taken for a feed', rewrite.looks_like_feed(body) is want)

    tok = encode_token(f'{up}/opds/v1.2/guarded-page')
    alice = {'authorization': 'Basic Zm9vOmJhcg=='}
    r = await c.get(f'/kobo-clara-hd-2e-bw/img/{tok}', headers=alice)
    check('premise: the right credentials fetch the guarded page', r.status_code == 200, f'status={r.status_code}')
    r = await c.get(f'/kobo-clara-hd-2e-bw/img/{tok}')
    check('a reader without credentials is not served the cached page', r.status_code == 401, f'status={r.status_code}')
    r = await c.get(f'/kobo-clara-hd-2e-bw/img/{tok}', headers={'authorization': 'Basic bWFsbG9yeTp4'})
    check('nor is a reader with other credentials', r.status_code == 401, f'status={r.status_code}')
    before = GUARDED_PAGE['hits']
    r = await c.get(f'/kobo-clara-hd-2e-bw/img/{tok}', headers=alice)
    check(
        'while the reader who fetched it is still served from the cache',
        r.status_code == 200 and GUARDED_PAGE['hits'] == before,
        f'status={r.status_code}, {GUARDED_PAGE["hits"] - before} upstream request(s)',
    )

    for shape in ('atom', 'bom', 'json', 'json-array'):
        for kind in ('plain', 'octet', 'none'):
            r = await c.get(f'/kobo-clara-hd-2e-bw/f/{encode_token(f"{up}/opds/v1.2/untyped/{shape}/{kind}")}')
            check(
                f'a {shape} feed served as {kind} is still rewritten',
                r.status_code == 200 and up not in r.text and '/kobo-clara-hd-2e-bw/' in r.text,
                f'status={r.status_code} {r.text[:60]!r}',
            )
    r = await c.get(f'/kobo-clara-hd-2e-bw/f/{encode_token(f"{up}/opds/v1.2/osd-as-xml")}')
    check(
        'an OpenSearch description served as plain XML is rewritten as one',
        '/kobo-clara-hd-2e-bw/s/' in r.text and '/opds/v1.2/search' not in r.text,
        r.text[-160:],
    )

    b = await c.get(f'/kobo-clara-hd-2e-bw/b/{encode_token(f"{up}/opds/v1.2/hostile")}')
    check('premise: the hostile feed is browsed', b.status_code == 200 and 'Vol 1' in b.text, f'status={b.status_code}')
    check(
        'a browse page links only to the proxy, never to a javascript: or data: URL',
        'javascript:' not in b.text and 'data:text' not in b.text,
    )

    big = encode_token(f'{up}/opds/v1.2/norange-big/file.cbz')
    with mock.patch.object(app_mod, 'FEED_MAX', 1 << 20), mock.patch.object(app_mod, 'PAGE_MAX', 1 << 20):
        for route in ('f', 'osd', 'b', 'bs', 'p', 'img'):
            _BIG['yielded'] = 0
            r = await _get(c, f'/kobo-clara-hd-2e-bw/{route}/{big}')
            await asyncio.sleep(0.3)
            pulled = _BIG['yielded']
            check(
                f'a /{route}/ token made for a 32 MB download gives up past its bound, with a 502',
                r.status_code == 502 and pulled < _BIG_TOTAL // 4,
                f'status={r.status_code} {pulled / 1024**2:.1f} MB of {_BIG_TOTAL / 1024**2:.0f} MB pulled',
            )


async def check_http_edges(c) -> None:
    up = 'http://127.0.0.1:8899'
    want = f'{up}/opds/v1.2/moved/r/0/2'
    for route in ('f', 'b'):
        r = await c.get(f'/kobo-clara-hd-2e-bw/{route}/{encode_token(f"{up}/opds/v1.2/moved")}')
        targets = [
            rewrite.decode_token(t)
            for t in re.findall(r'/kobo-clara-hd-2e-bw/\w+/([\w-]+)', r.text)
            if 'r/0/2' in rewrite.decode_token(t)
        ]
        check(
            f'a relative href is resolved against the URL that answered, not the one asked (/{route}/)',
            set(targets) == {want},
            f'{targets}',
        )

    moved_osd = encode_token(f'{up}/opds/v1.2/moved-search')
    r = await c.get(f'/kobo-clara-hd-2e-bw/osd/{moved_osd}')
    found = re.search(r'/kobo-clara-hd-2e-bw/s/([\w-]+)', r.text)
    check(
        'a relative search template is resolved against the URL that answered (/osd/)',
        found is not None and rewrite.decode_token(found.group(1)) == f'{up}/opds/v1.2/moved/found?q={{searchTerms}}',
        f'{rewrite.decode_token(found.group(1)) if found else r.text[:80]}',
    )
    r = await c.get(f'/kobo-clara-hd-2e-bw/bs/{moved_osd}', params={'q': 'moon'})
    check(
        'and browse search follows it to the moved results',
        r.status_code == 200 and 'found:moon' in r.text,
        f'status={r.status_code}',
    )

    r = await c.get(f'/no-such-profile/osd/{encode_token(f"{up}/opds/v1.2/upstream500")}')
    check(
        'an OpenSearch description under an unknown profile is 404, before any fetch',
        r.status_code == 404,
        f'{r.status_code}',
    )

    r = await _get(c, f'/kobo-clara-hd-2e-bw/f/{encode_token(f"{up}/opds/v1.2/proxyauth")}')
    check('an upstream 407 is the proxy failing, answered 502', r.status_code == 502, f'status={r.status_code}')
    check('and the reader is not handed a challenge it cannot answer', 'proxy-authenticate' not in r.headers)

    from inksetter import app as _app

    release = threading.Event()

    def busy_repack():
        release.wait(10.0)
        yield b'x'

    waiting = [
        asyncio.create_task(_app._repacking(busy_repack(), io.BytesIO(), _off_board()).__anext__()) for _ in range(40)
    ]
    try:
        await asyncio.sleep(0.3)
        try:
            probe = await asyncio.wait_for(asyncio.to_thread(lambda: 'ran'), 3.0)
        except TimeoutError:
            probe = 'starved'
        check(
            'downloads queued for a repack slot hold no worker thread while they wait',
            probe == 'ran',
            f'{len(waiting)} downloads, {_app.settings.repack_workers} slots: {probe}',
        )
    finally:
        release.set()
        for task in waiting:
            task.cancel()
        await asyncio.gather(*waiting, return_exceptions=True)


def _host_key_of(url: str) -> str | None:
    from inksetter.opds.upstream import host_key

    try:
        return host_key(url)
    except Exception:
        return None


async def check_no_stream(c) -> None:
    up = 'http://127.0.0.1:8899'
    strip = _strip_profile()
    check('premise: the webtoon profile is re-cut', strip.reslice)

    r = await c.get(f'/{strip.name}/catalog')
    feed = r.text
    check('a webtoon catalog is served', r.status_code == 200, f'status={r.status_code}')
    check('a webtoon feed offers no page stream', f'/{strip.name}/p/' not in feed and PSE_REL not in feed)
    check('nor the pse:count and pse:lastRead that go with it', 'pse:count' not in feed and 'pse:lastRead' not in feed)
    check('nor a stream placeholder', '{pageNumber}' not in feed and '{maxWidth}' not in feed)
    check(
        'the feed, download, cover and search links stay',
        all(f'/{strip.name}/{k}/' in feed for k in ('f', 'dl', 'img', 'osd')),
    )
    check('no upstream host leaks from a webtoon feed', up not in feed)

    token = encode_token(f'{up}/opds/v1.2/books/7/pages/{{pageNumber}}?zero_based=true&maxWidth={{maxWidth}}')
    fixed = encode_token(f'{up}/opds/v1.2/books/7/pages/50')
    divina = encode_token(f'{up}/opds/v2/books/7/manifest')
    webpub = encode_token(f'{up}/opds/v2/books/8/manifest')
    kept = dataclasses.replace(strip, name='smoke-webtoon-kept', reslice=False)
    profiles.PROFILES[kept.name] = kept
    try:
        r = await c.get(f'/{kept.name}/catalog')
        found = re.search(rf'/{kept.name}/p/([\w-]+)\?page=', r.text)
        check('the same profile with the re-cut off streams again', found is not None and 'pse:count="3"' in r.text)
        check(
            'premise: the refusal below uses the token the feed offers', found is not None and found.group(1) == token
        )
        r = await c.get(f'/{kept.name}/p/{token}', params={'page': 0, 'maxWidth': strip.width})
        check('and its stream serves a page', r.status_code == 200 and r.headers['content-type'].startswith('image/'))
        order = (await c.get(f'/{kept.name}/f/{divina}')).json().get('readingOrder', [])
        listed = [e['href'].split('/pf/')[-1] for e in order if '/pf/' in e['href']]
        check('premise: its Divina manifest lists every page through /pf/', len(listed) == 3, f'{len(listed)}')
        check('premise: the refusal below uses a token the manifest offers', fixed in listed)
        r = await c.get(f'/{kept.name}/pf/{fixed}')
        check('and /pf/ serves them', r.status_code == 200 and r.headers['content-type'].startswith('image/'))
        res = (await c.get(f'/{kept.name}/f/{webpub}')).json().get('resources', [])
        check('premise: a webpub routes its images through /pf/ too', any('/pf/' in e['href'] for e in res))
    finally:
        del profiles.PROFILES[kept.name]

    for route, tok in (('p', token), ('pf', fixed)):
        r = await c.get(f'/{strip.name}/{route}/{tok}', params={'page': 0, 'maxWidth': strip.width})
        check(f'/{route}/ refuses a webtoon profile', r.status_code == 404, f'status={r.status_code}')
        said = r.json().get('error', '') if r.headers.get('content-type', '').startswith('application/json') else ''
        check(f'and /{route}/ says to download the book instead', 'download' in said, f'{said!r}')
        r = await c.request('HEAD', f'/{strip.name}/{route}/{tok}', params={'page': 0})
        check(f'HEAD on /{route}/ is refused alike', r.status_code == 404, f'status={r.status_code}')
        r = await c.get(f'/{strip.name}/{route}/' + encode_token(f'{up}/opds/v1.2/upstream500'))
        check(
            f'the /{route}/ refusal comes before the upstream is asked', r.status_code == 404, f'status={r.status_code}'
        )

    man = (await c.get(f'/{strip.name}/f/{divina}')).json()
    check(
        'a webtoon Divina manifest lists no page to stream',
        man.get('readingOrder') == [] and '/pf/' not in json.dumps(man),
        f'{len(man.get("readingOrder", []))} entries',
    )
    book = (await c.get(f'/{strip.name}/f/{webpub}')).json()
    kinds = [e['href'].split('/')[4] for e in book.get('readingOrder', []) + book.get('resources', [])]
    check('a webpub keeps its chapter and stylesheet and loses only the page image', kinds == ['dl', 'dl'], f'{kinds}')

    ctx = rewrite.Ctx(profile=strip.name, public_base='http://proxy.test', base_url=f'{up}/opds/v2/catalog')
    doc = {
        'links': [{'rel': 'self', 'href': '/opds/v2/catalog', 'type': 'application/opds+json'}],
        'publications': [
            {
                'metadata': {'title': 'Vol 1'},
                'links': [
                    {
                        'rel': 'http://opds-spec.org/acquisition',
                        'href': '/opds/v1.2/books/7/file',
                        'type': 'application/vnd.comicbook+zip',
                    },
                    {'rel': [PSE_REL], 'href': '/opds/v1.2/books/7/stream', 'type': 'image/jpeg'},
                    {'href': '/opds/v1.2/books/7/pages/{pageNumber}', 'type': 'image/jpeg', 'templated': True},
                ],
            }
        ],
    }
    body = json.dumps(doc).encode()
    on = json.loads(rewrite.rewrite(body, ctx, 'image/png'))
    off = json.loads(rewrite.rewrite(body, ctx, 'image/png', stream=False))
    check(
        'premise: both OPDS 2 stream links map to /p/ when streaming',
        sum('/p/' in link['href'] for link in on['publications'][0]['links']) == 2,
    )
    kinds = [link['href'].split('/')[4] for link in off['publications'][0]['links']]
    check('OPDS 2 drops a stream link found by rel or by placeholder, and only those', kinds == ['dl'], f'{kinds}')
    check('the feed-level links are untouched', '/f/' in off['links'][0]['href'])


async def check_browse(c) -> None:
    up = 'http://127.0.0.1:8899'
    r = await c.get('/kobo-clara-hd-2e-bw/browse')
    html = r.text
    check('browse root served as html', r.status_code == 200 and 'text/html' in r.headers['content-type'])
    check('no upstream host reaches the page', up not in html)
    check('no upstream path reaches the page', '/opds/v1.2/' not in html)
    check('the page names the profile it rendered for', 'kobo-clara-hd-2e-bw' in html and '1072' in html)

    dl = re.findall(r'/kobo-clara-hd-2e-bw/dl/([\w-]+)', html)
    check('the acquisition entry offers one download', len(dl) == 1, f'{len(dl)} links')
    token = dl[0] if dl else ''
    check(
        'the download token points back at the upstream file',
        _decoded(token)[0] == f'{up}/opds/v1.2/books/7/file',
    )
    check(
        'the download token carries the cover, as the feed route does',
        _decoded(token)[1] == f'{up}/opds/v1.2/books/7/thumbnail',
    )
    check('the cover is rendered through the img route', len(re.findall(r'/kobo-clara-hd-2e-bw/img/[\w-]+', html)) == 1)
    box = math.gcd(profiles.COVER.width, profiles.COVER.height)
    check(
        'the css cover box is the cover profile box, so nothing is cropped',
        f'aspect-ratio:{profiles.COVER.width // box}/{profiles.COVER.height // box};' in web.CSS,
        f'{profiles.COVER.width}x{profiles.COVER.height}',
    )
    check('pse:count is shown as a page count', '3 pages' in html)
    check('the acquisition length is shown', '40.0 MB' in html)
    check('an acquisition feed renders as rows', 'Download CBZ' in html and 'class="grid"' not in html)

    form = re.search(r'<form class="q" action="([^"]+)"', html)
    check('a search form is offered', form is not None)
    action = form.group(1) if form else ''
    stok = action.rsplit('/', 1)[-1]
    check('the search form targets the browse search route', '/kobo-clara-hd-2e-bw/bs/' in action)
    check(
        'the search token is the description document, not a filled template',
        _decoded(stok)[0] == f'{up}/opds/v1.2/search',
    )
    r = await c.get(f'/kobo-clara-hd-2e-bw/bs/{stok}', params={'q': 'dune'})
    check('search resolves the description and runs the query', 'hits:dune' in r.text)
    check('the search box keeps the term', 'value="dune"' in r.text)

    form = (await c.get(f'/kobo-clara-hd-2e-bw/b/{encode_token(f"{up}/opds/v1.2/form-search")}')).text
    found = re.search(r'<form class="q" action="[^"]*/bs/([\w-]+)"', form)
    check(
        'a form-style search link reaches the browse page as the template it is',
        found is not None and _decoded(found.group(1))[0] == f'{up}/opds/v1.2/series{{?search}}',
        _decoded(found.group(1))[0] if found else 'no search form',
    )
    r = await _get(c, f'/kobo-clara-hd-2e-bw/bs/{found.group(1) if found else "x"}', params={'q': 'dune'})
    check('and searching it fills the template', r.status_code == 200 and 'hits:dune' in r.text, f'{r.status_code}')

    ntok = encode_token(f'{up}/opds/v1.2/nav')
    nav = (await c.get(f'/kobo-clara-hd-2e-bw/b/{ntok}')).text
    check('a feed with no acquisitions renders as a grid', 'class="grid"' in nav)
    check('navigation entries link into the browse route', '/kobo-clara-hd-2e-bw/b/' in nav)
    check('navigation entries do not link into the machine-readable feed route', '/kobo-clara-hd-2e-bw/f/' not in nav)
    check('an entry title is escaped', '<script>' not in nav and '&lt;script&gt;' in nav)
    check('a summary stands in when there is no page count', 'twelve of them' in nav)
    check(
        'the next link is offered as a browse link',
        f'/kobo-clara-hd-2e-bw/b/{encode_token(f"{up}/opds/v1.2/nav?p=2")}' in nav,
    )
    check(
        'the up link is offered as a browse link',
        f'/kobo-clara-hd-2e-bw/b/{encode_token(f"{up}/opds/v1.2/catalog")}' in nav,
    )
    check(
        "an entry's own navigation link is not hoisted into the pager",
        encode_token(f'{up}/opds/v1.2/nav?entrys-own') not in nav,
    )

    gtok = encode_token(f'{up}/opds/v1.2/negotiate')
    r = await c.get(f'/kobo-clara-hd-2e-bw/b/{gtok}', headers={'accept': 'text/html,application/xhtml+xml'})
    check(
        "the browser's Accept is not forwarded upstream",
        'upstream html' not in r.text and 'Download CBZ' in r.text,
    )

    v2 = encode_token(f'{up}/opds/v2/catalog')
    r = await c.get(f'/kobo-clara-hd-2e-bw/b/{v2}')
    check(
        'an OPDS 2.0 upstream gets an explanation, not a traceback',
        r.status_code == 200 and 'do not render' in r.text,
    )

    r = await c.get('/passthrough/browse')
    panel = web._panel(profiles.PROFILES['passthrough'])
    check(
        'a sizeless profile prints no dimensions at all',
        'original' in panel and not any(ch.isdigit() for ch in panel),
        panel,
    )
    check('and the page it renders says so', r.status_code == 200 and 'original' in r.text)
    check('browse on an unknown profile is 404', (await c.get('/nope/browse')).status_code == 404)

    r = await c.get(f'/kobo-clara-hd-2e-bw/dl/{token}', params={'job': 'job-1'})
    state = (await c.get('/kobo-clara-hd-2e-bw/dl-status/job-1')).json()
    check('a finished repack reports itself done', state['stage'] == 'done', f'{state}')
    check('and it got through every page', state['done'] == state['total'] == 3, f'{state}')
    check('a download link taken from the page returns a cbz while it is watched', r.content[:4] == b'PK\x03\x04')
    check(
        'an unknown job is a 404, not an empty answer',
        (await c.get('/kobo-clara-hd-2e-bw/dl-status/never-started')).status_code == 404,
    )
    check(
        'the status route checks the profile like every other',
        (await c.get('/nope/dl-status/job-1')).status_code == 404,
    )
    bad = encode_token(f'{up}/opds/v1.2/missing')
    await c.get(f'/kobo-clara-hd-2e-bw/dl/{bad}', params={'job': 'job-2'})
    check(
        'a download that never arrives is reported as failed',
        (await c.get('/kobo-clara-hd-2e-bw/dl-status/job-2')).json()['stage'] == 'error',
    )
    ptok = encode_token(f'{up}/opds/v1.2/books/7/file')
    await c.get(f'/passthrough/dl/{ptok}', params={'job': 'job-3'})
    check(
        'a profile that repacks nothing still finishes the job',
        (await c.get('/passthrough/dl-status/job-3')).json()['stage'] == 'done',
    )
    check(
        'the browser is told the upstream filename, so the token is not the name',
        r.headers.get('content-disposition') == 'attachment; filename="Fake Vol 1.cbz"',
        repr(r.headers.get('content-disposition')),
    )

    guard = encode_token(f'{up}/opds/v1.2/guarded')
    r = await c.get(f'/kobo-clara-hd-2e-bw/b/{guard}')
    check('a guarded upstream still answers 401', r.status_code == 401, f'status={r.status_code}')
    check(
        'and the challenge is forwarded, so the browser can prompt',
        r.headers.get('www-authenticate') == 'Basic realm="Komga", charset="UTF-8"',
        repr(r.headers.get('www-authenticate')),
    )
    r = await c.get(f'/kobo-clara-hd-2e-bw/b/{guard}', headers={'authorization': 'Basic Zm9vOmJhcg=='})
    check(
        'the credentials the browser then sends get through',
        r.status_code == 200 and 'Download CBZ' in r.text,
        f'status={r.status_code}',
    )
    r = await c.get(f'/kobo-clara-hd-2e-bw/f/{guard}')
    check(
        'the same challenge reaches a reader on the feed route',
        r.status_code == 401 and 'realm="Komga"' in r.headers.get('www-authenticate', ''),
    )
    r = await c.get(f'/kobo-clara-hd-2e-bw/b/{encode_token(f"{up}/opds/v1.2/silent401")}')
    check(
        'a 401 with no challenge of its own is still given one',
        r.status_code == 401 and r.headers.get('www-authenticate') == 'Basic realm="Inksetter"',
        repr(r.headers.get('www-authenticate')),
    )
    r = await c.get(f'/kobo-clara-hd-2e-bw/b/{encode_token(f"{up}/opds/v1.2/forbidden")}')
    check(
        'a 403 is not dressed up as a login prompt',
        r.status_code == 403 and 'www-authenticate' not in {k.lower() for k in r.headers},
    )
    r = await c.get(f'/kobo-clara-hd-2e-bw/b/{encode_token(f"{up}/opds/v1.2/missing")}')
    check(
        'and neither is a 404',
        r.status_code == 404 and 'www-authenticate' not in {k.lower() for k in r.headers},
    )
    html_accept = {'accept': 'text/html,application/xhtml+xml'}
    r = await c.get(f'/kobo-clara-hd-2e-bw/b/{guard}', headers=html_accept)
    check(
        'a browser that cancels the prompt gets a page, not raw json',
        'Sign in required' in r.text and r.text.lstrip()[:1] == '<',
        r.text[:60],
    )
    check(
        'and that page still carries the challenge',
        r.headers.get('www-authenticate') == 'Basic realm="Komga", charset="UTF-8"',
    )
    r = await c.get(f'/kobo-clara-hd-2e-bw/f/{guard}')
    check(
        'while a reader is still answered in json',
        r.headers['content-type'].startswith('application/json') and 'upstream status 401' in r.text,
        r.headers['content-type'],
    )
    r = await c.get('/nope/browse', headers=html_accept)
    check(
        'an unknown profile reads as a page in a browser too',
        r.status_code == 404 and 'Not found' in r.text and 'unknown profile' in r.text,
    )
    mangled = '/kobo-clara-hd-2e-bw/b/!!!not-a-token'
    r = await c.get(mangled, headers=html_accept)
    check(
        'a mangled link reads as a page in a browser, not raw json',
        r.status_code == 400 and r.headers['content-type'].startswith('text/html') and 'Bad request' in r.text,
        f'{r.status_code} {r.headers["content-type"]}',
    )
    r = await c.get('/kobo-clara-hd-2e-bw/b/<script>alert(1)', headers=html_accept)
    check(
        'and a hostile token echoed back on that page is escaped',
        r.status_code == 400 and '<script>' not in r.text and '&lt;script&gt;' in r.text,
        f'{r.status_code}',
    )
    r = await c.get(mangled)
    check(
        'while a reader is still told in json',
        r.status_code == 400 and r.headers['content-type'].startswith('application/json'),
        r.headers['content-type'],
    )

    home = (await c.get('/')).text
    check('the index links each profile into the browse pages', '/kobo-clara-hd-2e-bw/browse' in home)
    check(
        'the index still shows the catalog URL for readers',
        '/kobo-clara-hd-2e-bw/opds/v1.2/catalog</code>' in home,
    )
    check('the index does not name itself twice in the tab', '<title>Inksetter</title>' in home)


def _grid_columns(width: float) -> int | None:
    rule = next((ln for ln in web.CSS.splitlines() if ln.startswith('.grid{')), '')
    found = re.search(
        r'gap:\d+px (\d+)px;grid-template-columns:repeat\(auto-fill,'
        r'minmax\(max\((\d+)px,calc\(\(100% - (\d+)px\)/(\d+)\)\),1fr\)\)',
        rule,
    )
    if found is None:
        return None
    gap, least, taken, columns = (int(x) for x in found.groups())
    track = max(least, (width - taken) / columns)
    n = 1
    while (n + 1) * track + n * gap <= width:
        n += 1
    return n


def check_grid_columns() -> None:
    check(
        'the css says a fifth of the row, gaps taken out',
        'calc((100% - 64px)/5)' in web.CSS,
        next((ln for ln in web.CSS.splitlines() if ln.startswith('.grid{')), 'no .grid rule'),
    )
    check('a full-width window shows five covers', _grid_columns(1000 - 48) == 5)
    narrow = {w: _grid_columns(w) for w in (343, 500, 700)}
    check(
        'a narrow window drops rather than squeezing below the floor',
        narrow == {343: 2, 500: 3, 700: 4},
        f'{narrow}',
    )


def _entries_of(archive: bytes) -> dict[str, bytes]:
    z = zipfile.ZipFile(io.BytesIO(archive))
    return {n: z.read(n) for n in z.namelist()}


def check_repack_progress() -> None:
    seen = []
    blob = _cbz_bytes(4)
    out = b''.join(
        cbz.repack_iter(
            io.BytesIO(blob),
            profiles.PROFILES['kobo-clara-hd-2e-bw'],
            1,
            progress=lambda done, total: seen.append((done, total)),
        )
    )
    check('it counts every page exactly once, in order', seen == [(n, 4) for n in range(5)], f'{seen}')
    check('and the archive it produced is still whole', len(zipfile.ZipFile(io.BytesIO(out)).namelist()) == 5)

    big = _cbz_bytes(8)
    one, many = [], []
    b''.join(
        cbz.repack_iter(
            io.BytesIO(big),
            profiles.PROFILES['kobo-clara-hd-2e-bw'],
            1,
            progress=lambda done, total: one.append((done, total)),
        )
    )
    b''.join(
        cbz.repack_iter(
            io.BytesIO(big),
            profiles.PROFILES['kobo-clara-hd-2e-bw'],
            3,
            progress=lambda done, total: many.append((done, total)),
        )
    )
    check('eight pages are counted one by one', one == [(n, 8) for n in range(9)], f'{one}')
    check('the pooled repack counts the same way', many == one, f'{many}')

    counted = []
    cover = fake_page(9, 800, 1200)
    b3 = b''.join(
        cbz.repack_iter(
            io.BytesIO(blob),
            profiles.PROFILES['kobo-clara-hd-2e-bw'],
            1,
            cover=cover,
            progress=lambda done, total: counted.append((done, total)),
        )
    )
    check('a prepended cover is counted as a page too', counted[-1] == (5, 5), f'{counted[-1]}')
    check('and it really is in the archive', len(zipfile.ZipFile(io.BytesIO(b3)).namelist()) == 6)

    no_cb = b''.join(cbz.repack_iter(io.BytesIO(blob), profiles.PROFILES['kobo-clara-hd-2e-bw'], 1))
    check('watching a repack does not change what it produces', _entries_of(no_cb) == _entries_of(out))


def check_cover_on_the_pool() -> None:
    prof = profiles.PROFILES['kobo-clara-hd-2e-bw']
    cover = fake_page(9, 800, 1200)
    spans: list = []
    real = cbz.render_page

    def slow(buf, p, *a, **k):
        began = time.perf_counter()
        time.sleep(0.2)
        out = real(buf, p, *a, **k)
        spans.append((buf == cover, began, time.perf_counter()))
        return out

    with mock.patch.object(cbz, 'render_page', slow):
        got = b''.join(cbz.repack_iter(io.BytesIO(_cbz_bytes(8)), prof, 3, cover=cover))
    covers = [s for s in spans if s[0]]
    check('premise: the cover was rendered once, and the pages beside it', len(covers) == 1 and len(spans) == 9)
    check(
        'the page workers render pages while the cover renders, not after it',
        bool(covers) and min(s[1] for s in spans if not s[0]) < covers[0][2],
        f'first page render began {min(s[1] for s in spans if not s[0]) - covers[0][1]:+.2f} s after the cover began'
        if covers
        else 'no cover render',
    )
    names = zipfile.ZipFile(io.BytesIO(got)).namelist()
    check('and the cover is still the first entry', names[:1] == ['0000.png'], f'{names[:3]}')

    taken = [0]
    real_entries = cbz._entries

    def slow_entries(zin, infos, first=None):
        for item in real_entries(zin, infos, first):
            time.sleep(0.15)
            taken[0] += 1
            yield item

    with mock.patch.object(cbz, '_entries', slow_entries):
        stream = cbz.repack_iter(io.BytesIO(_cbz_bytes(8)), prof, 3, cover=cover)
        next(stream)
        at_first = taken[0]
        b''.join(stream)
    check(
        'with the archive slow to read, the cover goes out once it is ready, not once the pool is full',
        at_first < 2 * 3 - 1,
        f'{at_first} pages read when the first block went out, the pool holds {2 * 3}',
    )


async def check_trim_aside(c) -> None:
    up = 'http://127.0.0.1:8899'
    entered, released = threading.Event(), threading.Event()
    real_trim = app_mod.cache._trim

    def held():
        entered.set()
        released.wait(30)
        return real_trim()

    tok = encode_token(f'{up}/opds/v1.2/books/7/thumbnail?trim={time.time_ns()}')
    app_mod.cache._size = None
    with mock.patch.object(app_mod.cache, '_trim', held):
        try:
            try:
                r = await asyncio.wait_for(c.get(f'/kobo-clara-hd-2e-bw/img/{tok}'), 10)
                answered = r.status_code
            except TimeoutError:
                answered = 'still waiting after 10 s'
            started = await asyncio.to_thread(entered.wait, 10)
        finally:
            released.set()
        for _ in range(200):
            if not app_mod.cache._trimming:
                break
            await asyncio.sleep(0.05)
    check('premise: a page fetched with the cache size unknown starts a trim', started)
    check('and the page is answered while that trim is still running', answered == 200, f'{answered}')
    check(
        'the trim then finishes and knows the cache size',
        not app_mod.cache._trimming and app_mod.cache._size is not None,
    )


def check_job_board() -> None:
    board = app_mod.Jobs(limit=3, ttl=900.0)
    board.set('a', stage='fetching')
    check('a job can be read back', board.get('a')['stage'] == 'fetching')
    board.set('a', stage='repacking', done=7, total=9)
    check('and updated in place', board.get('a') == {'stage': 'repacking', 'done': 7, 'total': 9})
    check('an unknown job is unknown', board.get('zzz') is None)
    check('a bogus id is refused outright', (board.set('../etc', stage='x'), board.get('../etc'))[1] is None)
    check('an over-long id is refused too', (board.set('x' * 65, stage='x'), board.get('x' * 65))[1] is None)
    for name in ('b', 'c', 'd', 'e'):
        board.set(name, stage='fetching')
    check('the board cannot grow past its limit', len(board._board) == 3, f'{len(board._board)}')
    check('and it is the oldest that goes', board.get('a') is None and board.get('e') is not None)

    stale = app_mod.Jobs(limit=8, ttl=-1.0)
    stale.set('old', stage='fetching')
    stale.set('new', stage='fetching')
    check('an entry older than the ttl is swept', stale.get('old') is None)


async def _status_json(c) -> dict:
    return (await c.get('/status', headers={'accept': 'application/json'})).json()


def _finished(snap: dict, name: str) -> dict:
    return next((d for d in snap['downloads'] if d['finished'] and d['name'] == name), {})


async def _prefetch_settled() -> None:
    for _ in range(600):
        if all(t.done() for t in app_mod.prefetcher._tasks):
            return
        await asyncio.sleep(0.05)


async def check_status(c) -> None:
    import logging as _logging

    from inksetter import __version__, kavita
    from inksetter import status as status_mod

    up = 'http://127.0.0.1:8899'
    board = app_mod.board

    r = await c.get('/status', headers={'accept': 'text/html'})
    check(
        'the status page answers a browser in html',
        r.status_code == 200 and 'text/html' in r.headers['content-type'] and '<h1>Status</h1>' in r.text,
        f'status={r.status_code}',
    )
    j = await c.get('/status')
    check(
        'and anything else in json',
        j.status_code == 200 and j.headers['content-type'].startswith('application/json'),
        j.headers.get('content-type', ''),
    )
    check('which carries the version', j.json().get('version') == __version__)
    with mock.patch.object(cores, 'available', wraps=cores.available) as budget:
        shown = (await c.get('/status')).json().get('cpus')
    check(
        'the CPU budget is read once, not on every refresh',
        budget.call_count == 0 and shown == cores.available(),
        f'{budget.call_count} reads, {shown} shown',
    )
    check('HEAD is answered too', (await c.head('/status')).status_code == 200)
    check('the landing page links to it', 'href="http://proxy.test/status"' in (await c.get('/')).text)
    check('the page refreshes itself', f'}},{web.REFRESH_MS});' in r.text)

    tok = encode_token(f'{up}/opds/v1.2/books/7/file')
    dl = await c.get(f'/kobo-clara-hd-2e-bw/dl/{tok}', params={'job': 'status-1'})
    snap = await _status_json(c)
    row = _finished(snap, 'Fake Vol 1.cbz')
    check('premise: the download went through', dl.content[:4] == b'PK\x03\x04')
    check(
        'a finished download is listed under the name the upstream gave it',
        row.get('profile') == 'kobo-clara-hd-2e-bw' and row.get('stage') == 'done',
        f'{snap["downloads"][:2]}',
    )
    check('the newest finished download comes first', next(d for d in snap['downloads'] if d['finished']) == row)
    check(
        'with its pages counted and the bytes it sent',
        row.get('done') == row.get('total') == 3 and row.get('sent') == len(dl.content),
        f'{row} against {len(dl.content)} bytes',
    )
    check(
        'and the job board still hears of it',
        (await c.get('/kobo-clara-hd-2e-bw/dl-status/status-1')).json()['stage'] == 'done',
    )
    html = (await c.get('/status', headers={'accept': 'text/html'})).text
    check('the page shows it as ready', 'Fake Vol 1.cbz' in html and '>Ready</span>' in html)
    check('no upstream host or path reaches the page', up not in html and '/opds/v1.2/' not in html)

    raw = await c.get(f'/passthrough/dl/{tok}', params={'job': 'status-3'})
    row = _finished(await _status_json(c), 'Fake Vol 1.cbz')
    check(
        'a download passed through untouched is listed too, with what it sent',
        row.get('profile') == 'passthrough' and row.get('stage') == 'done' and row.get('sent') == len(raw.content),
        f'{row}',
    )
    await c.get(f'/kobo-clara-hd-2e-bw/dl/{encode_token(f"{up}/opds/v1.2/missing")}')
    row = _finished(await _status_json(c), 'missing')
    check('a download that fails is listed as failed, named after its URL', row.get('stage') == 'error', f'{row}')

    def blocks():
        yield b'a' * 10
        yield b'b' * 10

    track = board.begin('kobo-clara-hd-2e-bw', 'Half Vol.cbz', lambda **f: app_mod.jobs.set('status-2', **f))
    track.update(stage='repacking', done=1, total=3)
    gen = app_mod._repacking(blocks(), io.BytesIO(), track)
    await gen.__anext__()
    snap = await _status_json(c)
    row = next((d for d in snap['downloads'] if d['name'] == 'Half Vol.cbz'), {})
    check(
        'a download under way is listed as running, with its pages and bytes so far',
        row.get('finished') is False and row.get('done') == 1 and row.get('sent') == 10,
        f'{row}',
    )
    check('and it heads the list', snap['downloads'][0] == row)
    html = (await c.get('/status', headers={'accept': 'text/html'})).text
    check('the page shows its progress', '>Repacking 1 / 3</span>' in html and '<span>1 running</span>' in html)
    await gen.aclose()
    row = _finished(await _status_json(c), 'Half Vol.cbz')
    check('a reader that goes away leaves it stopped, not failed', row.get('stage') == 'stopped', f'{row}')
    check(
        'while the job board, which knows no such stage, says failed as it always did',
        app_mod.jobs.get('status-2')['stage'] == 'error',
    )
    track.update(stage='repacking', done=3, total=3)
    check('a download that has finished takes no more news', _finished(await _status_json(c), 'Half Vol.cbz') == row)

    ghost = board.begin('kobo-clara-hd-2e-bw', 'Ghost.cbz')
    with mock.patch.object(status_mod, 'STALE', -1.0):
        row = _finished(board.snapshot(), 'Ghost.cbz')
    check('a download with no news for too long is let go as lost', row.get('stage') == 'lost', f'{row}')
    ghost.finish('done')
    check('and a late word does not bring it back', _finished(board.snapshot(), 'Ghost.cbz').get('stage') == 'lost')

    hostile = board.begin('kobo-clara-hd-2e-bw', '<script>alert(1)</script>.cbz')
    hostile.finish('done')
    html = (await c.get('/status', headers={'accept': 'text/html'})).text
    check('a name from upstream is escaped', '<script>alert' not in html and '&lt;script&gt;alert' in html)

    ptok = encode_token(f'{up}/opds/v1.2/books/7/pages/{{pageNumber}}?zero_based=true&maxWidth={{maxWidth}}')
    before = await _status_json(c)
    for _ in range(2):
        await c.get(f'/kobo-clara-hd-2e-bw/p/{ptok}', params={'page': '41', 'maxWidth': '733'})
    await _prefetch_settled()
    after = await _status_json(c)
    a, b = before['pages'], after['pages']
    check(
        'a page fetched twice is served twice, once from the cache',
        (b['served'] - a['served'], b['hits'] - a['hits']) == (2, 1),
        f'served +{b["served"] - a["served"]}, hits +{b["hits"] - a["hits"]}',
    )
    check(
        'pages fetched ahead are rendered, but not counted as served',
        b['ahead'] - a['ahead'] == app_mod.settings.prefetch
        and b['rendered'] - a['rendered'] == 1 + app_mod.settings.prefetch,
        f'ahead +{b["ahead"] - a["ahead"]}, rendered +{b["rendered"] - a["rendered"]}',
    )
    check(
        'render and answer times are measured',
        b['render_ms'] is not None and b['answer_ms'] is not None and b['render_ms']['of'] >= 3,
        f'{b["render_ms"]} {b["answer_ms"]}',
    )
    await asyncio.gather(
        *(c.get(f'/kobo-clara-hd-2e-bw/p/{ptok}', params={'page': '47', 'maxWidth': '733'}) for _ in range(2))
    )
    await _prefetch_settled()
    after = await _status_json(c)
    a, b = b, after['pages']
    check(
        'two readers asking at once for one page are both counted, the second from the cache it waited for',
        (b['served'] - a['served'], b['hits'] - a['hits']) == (2, 1),
        f'served +{b["served"] - a["served"]}, hits +{b["hits"] - a["hits"]}',
    )
    await c.get(f'/kobo-clara-hd-2e-bw/img/{encode_token(f"{up}/opds/v1.2/books/7/thumbnail?status={time.time_ns()}")}')
    later = await _status_json(c)
    check(
        'a cover is counted apart from the pages',
        later['covers']['served'] - after['covers']['served'] == 1
        and (later['pages']['served'], later['pages']['rendered']) == (b['served'], b['rendered']),
        f'{later["covers"]} {later["pages"]["served"]}',
    )

    bad = io.BytesIO()
    with zipfile.ZipFile(bad, 'w') as z:
        z.writestr('p000.jpg', fake_page(0))
        z.writestr('p001.jpg', b'not an image at all')
    b''.join(cbz.repack_iter(io.BytesIO(bad.getvalue()), profiles.PROFILES['kobo-clara-hd-2e-bw'], 1))
    problems = (await _status_json(c))['problems']
    check(
        'a page that fails inside a download is reported, newest first',
        problems and 'p001.jpg' in problems[0]['message'] and problems[0]['where'] == 'imaging.cbz',
        f'{problems[:1]}',
    )

    keyed = f'{up}/api/opds/{SEAL_KEY}'
    with _catalog(kavita, keyed), _catalog(app_mod, keyed):
        _logging.getLogger('inksetter.opds').warning('a fetch of %s/series/1 went wrong', keyed)
        named = app_mod._download_name(f'{keyed}/series/1/volume/2/chapter/3/download/{SEAL_KEY}', {})
        html = (await c.get('/status', headers={'accept': 'text/html'})).text
        snap = await _status_json(c)
    check('premise: the warning reaches the page', 'went wrong' in html and 'series/1' in html)
    check(
        'and the upstream key does not, in html or in json',
        SEAL_KEY not in html and SEAL_KEY not in json.dumps(snap),
    )
    check('the upstream is named by its host alone', snap['upstream'] == '127.0.0.1:8899 (Kavita)', snap['upstream'])
    check('a download named after its URL does not carry the key either', SEAL_KEY not in named, named)

    for label, header, want in (
        ('a plain filename', 'attachment; filename="Plain.cbz"', 'Plain.cbz'),
        ('an RFC 5987 filename', "attachment; filename*=UTF-8''Zo%C3%AB%20v1.cbz", 'Zoë v1.cbz'),
        ('no header at all', '', 'Volume%201.cbz'),
    ):
        got = app_mod._download_name(f'{up}/opds/v1.2/books/Volume%25201.cbz', {'content-disposition': header})
        check(f'a download is named from {label}', got == want, got)

    small = status_mod.Board(keep=2, problems=2)
    for i in range(4):
        small.begin('p', f'v{i}').finish('done')
        small.problem(time.time(), 'WARNING', 'inksetter.x', f'm{i}')
    kept = small.snapshot()
    check(
        'the board keeps only the latest downloads and problems',
        [d['name'] for d in kept['downloads']] == ['v3', 'v2']
        and [p['message'] for p in kept['problems']] == ['m3', 'm2'],
        f'{[d["name"] for d in kept["downloads"]]} {[p["message"] for p in kept["problems"]]}',
    )


async def check_logo(c) -> None:
    packaged = pathlib.Path(app_mod.__file__).with_name(web.LOGO).read_bytes()
    for path in (f'/{web.LOGO}', '/favicon.ico'):
        r = await c.get(path)
        check(f'{path} is served', r.status_code == 200, f'status={r.status_code}')
        check(f'{path} is a png', r.headers['content-type'] == 'image/png')
        check(f'{path} is the packaged file, byte for byte', r.content == packaged, f'{len(r.content)} bytes')
        check(f'{path} is cacheable', 'max-age' in r.headers.get('cache-control', ''))

    im = pyvips.Image.new_from_buffer(packaged, '')
    check('the logo is square and has transparency', im.width == im.height and im.hasalpha(), f'{im.width}x{im.height}')

    home = (await c.get('/')).text
    feed = (await c.get('/kobo-clara-hd-2e-bw/browse')).text
    for name, html in (('landing', home), ('browse', feed)):
        check(f'the {name} page declares the icon', 'rel="icon" type="image/png"' in html)
        check(f'the {name} page points the icon at the served route', f'/{web.LOGO}"' in html)

    check('the landing page wears the logo in its header', 'class="mark"' in home)
    check('and the header is the big one', "class='hero'" in home)
    check('which is centred', 'header.hero{align-items:center;justify-content:center' in web.CSS)
    check('the opening line is its own thing, not a breadcrumb', '<p class="lede">' in home)
    lede = re.search(r'p\.lede\{font-size:([\d.]+)px', web.CSS)
    crumbs = re.search(r'\.crumbs\{font-size:([\d.]+)px', web.CSS)
    check(
        'and reads larger than the breadcrumbs it used to borrow from',
        lede and crumbs and float(lede.group(1)) > float(crumbs.group(1)),
        f'lede {lede.group(1) if lede else "?"}px vs crumbs {crumbs.group(1) if crumbs else "?"}px',
    )
    check('an inner page does not repeat the hero', 'class="mark"' not in feed and "class='hero'" not in feed)
    check(
        'the logo rides in its own request, not inside the page',
        'data:image' not in home and len(home) < 60_000,
        f'{len(home)} bytes',
    )
    err = (await c.get('/nope/browse', headers={'accept': 'text/html'})).text
    check('even an error page gets a favicon', 'rel="icon"' in err)


async def check_landing_groups(c) -> None:
    titles = [t for t, _ in web.GROUPS]
    placed = {n: web.group_of(p) for n, p in profiles.PROFILES.items()}
    check('and no group is left empty', set(placed.values()) == set(titles), f'{set(titles) - set(placed.values())}')

    by_group: dict[str, list[str]] = {t: [] for t in titles}
    for name, title in placed.items():
        by_group.setdefault(title, []).append(name)
    check(
        'the panel sorts the devices, not the names',
        all(profiles.PROFILES[n].panel == 'kaleido' for n in by_group['Colour'])
        and all(profiles.PROFILES[n].panel == 'mono' for n in by_group['Black and white']),
    )
    check(
        'a webtoon profile is filed as webtoon, not as the colour panel it runs on',
        {n for n, p in profiles.PROFILES.items() if p.reslice} == set(by_group['Webtoon'])
        and all(profiles.PROFILES[n].panel == 'kaleido' for n in by_group['Webtoon']),
        f'{sorted(by_group["Webtoon"])}',
    )
    check(
        'a profile that renders nothing is not called black and white',
        by_group['No processing'] == ['passthrough'],
        f'{by_group["No processing"]}',
    )

    home = (await c.get('/')).text
    shown = re.findall(r'<h2 class="group">([^<]+)<span>(\d+)</span>', home)
    check(
        'each heading counts what is under it',
        [(t, str(len(by_group[t]))) for t in titles] == shown,
        f'{shown}',
    )
    check(
        'every profile is still listed exactly once',
        [home.count(f'/{n}/browse') for n in profiles.PROFILES] == [1] * len(profiles.PROFILES),
    )
    check(
        'and still shows its catalog URL',
        all(f'/{n}/opds/v1.2/catalog</code>' in home for n in profiles.PROFILES),
    )
    order = re.findall(r'href="http://proxy\.test/([\w-]+)/browse"', home)
    check(
        'names run alphabetically inside a group',
        all(sorted(by_group[t]) == [n for n in order if placed[n] == t] for t in titles),
    )
    walked = list(dict.fromkeys(placed[n] for n in order))
    check(
        'the groups run in the declared order, each one only once',
        walked == [t for t in titles if by_group[t]],
        f'{walked}',
    )


def _catalog_urls(html: str) -> list[str]:
    return re.findall(r'<code>([^<]*)/catalog</code>', html)


async def check_reachable_urls(c) -> None:
    lan = '192.168.1.20'
    unset = dataclasses.replace(app_mod.settings, public_base='')

    async def landing(host: str, address: str = lan, settings=unset) -> str:
        with (
            mock.patch.object(app_mod, 'settings', settings),
            mock.patch.object(app_mod, '_lan_address', lambda: address),
        ):
            return (await c.get('/', headers={'host': host})).text

    for host in ('localhost:8080', '127.0.0.1:8080', '[::1]:8080', 'inksetter.localhost:8080'):
        home = await landing(host)
        urls = _catalog_urls(home)
        check(
            f'opened as {host}, the catalog URLs carry the network address instead',
            urls and all(u.startswith(f'http://{lan}:8080/') for u in urls),
            urls[0] if urls else 'no catalog URLs',
        )
        check(
            f'while the links on the page stay on {host}, which this browser reaches',
            f'href="http://{host}/kobo-clara-hd-2e-bw/browse"' in home and f'href="http://{host}/status"' in home,
        )

    home = await landing('localhost')
    check(
        'a default port stays left out',
        _catalog_urls(home) and all(u.startswith(f'http://{lan}/') for u in _catalog_urls(home)),
        f'{_catalog_urls(home)[:1]}',
    )
    for host in ('192.168.1.5:8080', 'nas.lan:8080'):
        home = await landing(host)
        check(
            f'opened as {host}, the URLs are left as they came',
            all(u.startswith(f'http://{host}/') for u in _catalog_urls(home)),
            f'{_catalog_urls(home)[:1]}',
        )
    home = await landing('localhost:8080', settings=dataclasses.replace(unset, public_base='http://localhost:9000'))
    check(
        'PUBLIC_BASE wins over the network address, even when it names localhost',
        all(u.startswith('http://localhost:9000/') for u in _catalog_urls(home)),
        f'{_catalog_urls(home)[:1]}',
    )
    home = await landing('localhost:8080', address='')
    check(
        'with no network address to offer, the URLs stay on localhost',
        all(u.startswith('http://localhost:8080/') for u in _catalog_urls(home)),
    )

    found = app_mod._lan_address()
    check(
        'the address found on this machine is a dotted IPv4 one that is not loopback, or none',
        found == '' or (re.fullmatch(r'\d{1,3}(\.\d{1,3}){3}', found) and not found.startswith('127.')),
        found,
    )
    mark = pathlib.Path(TMP) / 'dockerenv'
    mark.write_text('')
    with mock.patch.object(app_mod, 'CONTAINER_MARKS', (str(mark),)):
        check('inside a container, which cannot know the host address, there is none', app_mod._lan_address() == '')
    sent: list = []

    class Probe:
        def __init__(self, *_a):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def connect(self, target):
            sent.append(target)

        def getsockname(self):
            return ('127.0.1.1', 5)

    fake = mock.Mock(socket=Probe, AF_INET=socket.AF_INET, SOCK_DGRAM=socket.SOCK_DGRAM)
    with mock.patch.object(app_mod, 'socket', fake), mock.patch.object(app_mod, 'CONTAINER_MARKS', ()):
        check('a loopback answer is no address', app_mod._lan_address() == '')
    check('the probe asks after a documentation address, which nothing answers', sent == [('192.0.2.1', 9)], f'{sent}')


async def check_kavita_redirect() -> None:
    from inksetter import kavita

    up = 'http://127.0.0.1:8899'
    book = f'{up}/moved/api/opds/{SEAL_KEY}/series/21/volume/265/chapter/1/download/x.cbz'
    KAVITA_API.update(auth=[], asked=[])
    with _catalog(kavita, f'{up}/moved/api/opds/{SEAL_KEY}'), mock.patch.object(kavita, '_kavita', kavita._Kavita()):
        got = await kavita._kavita.series_metadata(21)
        cover = await kavita.cover_url(book)
    check(
        'a Kavita behind a redirect is followed for its metadata, as a feed is',
        got is not None
        and got['series']['name'] == 'Redirected Manga'
        and got['numbers'] == {265: 1}
        and got['manga'] is True,
        f'{got}',
    )
    check(
        'its sign-in reaches it past the redirect, the key sent once',
        KAVITA_API['auth'] == [f'apiKey={SEAL_KEY}&pluginName=inksetter'],
        f'{KAVITA_API["auth"]}',
    )
    check(
        'and every lookup with it',
        sorted(KAVITA_API['asked']) == [('library', 3), ('metadata', 21), ('series', 21), ('volumes', 21)],
        f'{KAVITA_API["asked"]}',
    )
    check('so the download takes its cover from Kavita', bool(cover) and 'volumeId=265' in cover, f'{cover}')


async def check_kavita_stream(c) -> None:
    from inksetter import kavita

    up = 'http://127.0.0.1:8899'
    prof = 'kobo-clara-hd-2e-bw'
    reader = 'KOReader/2025.10 (https://koreader.rocks/) LuaSocket/3.1.0'
    total = KAVITA_STREAM['pages']

    def linked(attrs: str) -> str:
        body = (
            '<feed xmlns="http://www.w3.org/2005/Atom" xmlns:pse="http://vaemendis.net/opds-pse/ns"><entry>'
            f'<link rel="{PSE_REL}" type="image/jpeg" href="/b/{{pageNumber}}" {attrs}/></entry></feed>'
        )
        try:
            out = rewrite.rewrite_atom(body.encode(), rewrite.Ctx(prof, 'http://proxy.test', f'{up}/x'), None)
        except Exception as exc:
            return f'escaped: {type(exc).__name__}'
        found = re.search(rb'href="([^"]*)"', out)
        return found.group(1).decode().replace('&amp;', '&') if found else ''

    check(
        "a stream link carries the book's page count",
        linked('pse:count="7"').endswith('?page={pageNumber}&maxWidth={maxWidth}&count=7'),
        linked('pse:count="7"'),
    )
    for label, attrs in (
        ('none', ''),
        ('no number', 'pse:count="seven"'),
        ('nought', 'pse:count="0"'),
        ('thousands of digits long', f'pse:count="{"9" * 5000}"'),
    ):
        got = linked(attrs)
        check(f'and none when the count is {label}', got.endswith('&maxWidth={maxWidth}'), got)
    feed = (await c.get(f'/{prof}/catalog')).text
    check('the catalog passes its count on', re.search(r'/p/[\w-]+\?page=[^"]*&amp;count=3"', feed) is not None)

    def stream(chapter: int) -> str:
        return encode_token(
            f'{up}/api/opds/{SEAL_KEY}/image?libraryId=1&seriesId=2&volumeId=3'
            f'&chapterId={chapter}&pageNumber={{pageNumber}}'
        )

    async def read(tok: str, page: int, method: str = 'GET') -> int | str:
        params = {'page': str(page), 'maxWidth': '1072', 'count': str(total)}
        try:
            r = await c.request(method, f'/{prof}/p/{tok}', params=params, headers={'user-agent': reader})
        except Exception as exc:
            return f'escaped: {type(exc).__name__}'
        await _prefetch_settled()
        return r.status_code

    def fetched(chapter: int) -> list:
        return sorted((n, agent) for ch, n, agent in KAVITA_STREAM['fetched'] if ch == chapter)

    def saved(chapter: int) -> list:
        return [n for ch, n in KAVITA_STREAM['saved'] if ch == chapter]

    KAVITA_STREAM.update(fetched=[], saved=[], lag=0.0)
    first = await read(stream(1), total - 3)
    check(
        "premise: without a Kavita catalog the pages read ahead go with the reader's own agent, as they always did",
        first == 200 and fetched(1) == [(n, reader) for n in range(total - 3, total)],
        f'{fetched(1)}',
    )
    await read(stream(1), total - 1)
    check(
        'nothing past the last page is read ahead',
        max(n for n, _ in fetched(1)) == total - 1,
        f'{sorted({n for n, _ in fetched(1)})}',
    )

    with _catalog(kavita, f'{up}/api/opds/{SEAL_KEY}'):
        KAVITA_STREAM.update(fetched=[], saved=[])
        tok = stream(2)
        status = await read(tok, 0)
        unread = kavita.UNREAD_AGENT
        check(
            'from Kavita, Inksetter fetches every page as an agent Kavita does not count,'
            " and tells it of the page read with the reader's own",
            status == 200 and fetched(2) == sorted([(0, unread), (0, reader), (1, unread), (2, unread)]),
            f'{fetched(2)}',
        )
        check('so Kavita saves the page read and nothing read ahead', saved(2) == [0], f'{saved(2)}')
        whole, aread, hops, hop = [], httpx.Response.aread, [], asyncio.to_thread

        async def spy(resp):
            whole.append(str(resp.url))
            return await aread(resp)

        def hopped(func, /, *args, **kwargs):
            frame, lane = sys._getframe(1), False
            while frame is not None:
                lane = lane or frame.f_globals.get('__name__') == kavita.__name__
                frame = frame.f_back
            hops.append((getattr(func, '__name__', ''), lane))
            return hop(func, *args, **kwargs)

        gathered, chunker = [], httpx._models.ByteChunker

        class Gathering(chunker):
            def __init__(self, chunk_size=None):
                frame = sys._getframe(1)
                while frame is not None and frame.f_globals.get('__name__') != kavita.__name__:
                    frame = frame.f_back
                if frame is not None:
                    gathered.append(chunk_size)
                super().__init__(chunk_size=chunk_size)

        with (
            mock.patch.object(httpx.Response, 'aread', spy),
            mock.patch.object(asyncio, 'to_thread', hopped),
            mock.patch.object(httpx._models, 'ByteChunker', Gathering),
        ):
            await read(tok, 1)
        check(
            'a page read ahead is served from the cache, and Kavita still hears of it',
            saved(2) == [0, 1] and fetched(2).count((1, unread)) == 1,
            f'{saved(2)}, {fetched(2)}',
        )
        check(
            'without Inksetter holding the page it tells Kavita of in memory',
            not [u for u in whole if 'chapterId=2&' in u and u.endswith('pageNumber=1')],
            f'{whole}',
        )
        check(
            'or a thread for each piece of it',
            ('get', False) in hops and not [name for name, lane in hops if lane],
            f'{hops}',
        )
        check(
            'nor gathers it into pieces bigger than the network handed over',
            gathered and not any(gathered),
            f'chunk sizes {gathered}',
        )
        await read(tok, 0)
        check('turning back is heard too', saved(2) == [0, 1, 0], f'{saved(2)}')
        await read(tok, total - 1)
        check(
            "the last page goes with the reader's agent, so Kavita marks the chapter read as it would",
            saved(2)[-1:] == [total],
            f'{saved(2)}',
        )
        check('and nothing past it is fetched', max(n for n, _ in fetched(2)) == total - 1)
        heard = len(saved(2))
        await read(tok, 2, 'HEAD')
        check('a HEAD is not reading', len(saved(2)) == heard, f'{saved(2)}')

    tok = stream(3)
    for n in range(5):
        await read(tok, n)
    with _catalog(kavita, f'{up}/api/opds/{SEAL_KEY}'):
        KAVITA_STREAM.update(fetched=[], saved=[], lag=0.15)
        KAVITA_STREAM['gate'].clear()
        waiting = None
        try:
            for n in range(5):
                params = {'page': str(n), 'maxWidth': '1072', 'count': str(total)}
                await c.get(f'/{prof}/p/{tok}', params=params, headers={'user-agent': reader})
                asked = time.monotonic() + 10
                while n == 0 and not fetched(3) and time.monotonic() < asked:
                    await asyncio.sleep(0.02)
            waiting = fetched(3)
        finally:
            KAVITA_STREAM['gate'].set()
            await _prefetch_settled()
            KAVITA_STREAM['lag'] = 0.0
    check(
        'premise: every page turned was in the cache, and the rest were turned while Kavita still held the first',
        fetched(3) and all(agent == reader for _, agent in fetched(3)) and waiting and waiting[0] == (0, reader),
        f'{waiting}',
    )
    order = saved(3)
    check(
        'pages turned faster than Kavita answers reach it in the order they were read, the last one last',
        order and order == sorted(order) and order[-1] == 4,
        f'{order}',
    )


async def _koreader_last_page(c, link: str) -> int | None:
    try:
        chapter = re.search(r'chapterId=([0-9A-Za-z]+)', link).group(1)
        key = re.search(r'opds/(.+)/image', link).group(1)
        base = re.search(r'(.+)/api', link).group(1)
        auth = await c.post(f'{base}/api/Plugin/authenticate?apiKey={key}&pluginName=KOReader-OPDS')
        if auth.status_code != 200:
            return 0
        bearer = re.search(r'"token":"(.+)","refresh', auth.text[:2048]).group(1)
        asked = f'{base}/api/Reader/get-progress?chapterId={chapter}'
        progress = await c.get(asked, headers={'Authorization': f'Bearer {bearer}'})
    except AttributeError:
        return 0
    if progress.status_code != 200:
        return 0
    found = re.search(r'"pageNum":(.+),"seriesId', progress.text[:2048])
    return int(found.group(1)) if found and found.group(1).isdecimal() else None


async def check_kavita_resume(c) -> None:
    from inksetter import kavita

    up = 'http://127.0.0.1:8899'
    prof = 'kobo-clara-hd-2e-bw'
    keyed = f'{up}/api/opds/{SEAL_KEY}/feed'
    reader = 'KOReader/2025.10 (https://koreader.rocks/) LuaSocket/3.1.0'
    query = 'libraryId=1&seriesId=2&volumeId=3&chapterId=41&pageNumber={pageNumber}'

    def stream_link(chapter: int = 41) -> str:
        body = (
            '<feed xmlns="http://www.w3.org/2005/Atom" xmlns:pse="http://vaemendis.net/opds-pse/ns"><entry>'
            f'<link rel="{PSE_REL}" type="image/jpeg" pse:count="6" href="/api/opds/{SEAL_KEY}/image?libraryId=1'
            f'&amp;seriesId=2&amp;volumeId=3&amp;chapterId={chapter}&amp;pageNumber={{pageNumber}}"/></entry></feed>'
        )
        ctx = rewrite.Ctx(prof, 'http://proxy.test', f'{up}/api/opds/{SEAL_KEY}/series/2')
        out = rewrite.rewrite_atom(body.encode(), ctx, None)
        return re.search(rb'href="([^"]*)"', out).group(1).decode().replace('&amp;', '&')

    def read_ahead() -> list:
        return sorted(n for ch, n, agent in KAVITA_STREAM['fetched'] if ch == 41 and agent == kavita.UNREAD_AGENT)

    KAVITA_STREAM.update(fetched=[], saved=[], lag=0.0)
    plain = stream_link()
    check(
        'without a Kavita catalog a stream link keeps its plain shape',
        '/api/' not in plain.partition('?')[0] and 'chapterId' not in plain,
        plain,
    )
    for method, route in (('POST', 'api/Plugin/authenticate'), ('GET', 'api/Reader/get-progress?chapterId=41')):
        r = await _send(c, method, f'/{prof}/{route}')
        check(f'and no {route.partition("?")[0]} answers for it', r.status_code == 404, f'status={r.status_code}')
    with _catalog(kavita, keyed), _catalog(app_mod, keyed), mock.patch.object(kavita, '_kavita', kavita._Kavita()):
        link = stream_link()
        check(
            "from Kavita a stream link is Kavita's own, its query whole, under the profile, with no key or token",
            link == f'http://proxy.test/{prof}/api/opds/inksetter/image?{query}&maxWidth={{maxWidth}}&count=6',
            link,
        )
        first = await _koreader_last_page(c, link)
        check(
            "KOReader's lookup of a chapter never opened finds page 0, so a Page stream opens on the first page",
            first == 0,
            f'{first}',
        )
        r = await c.get(link.replace('{pageNumber}', '3').replace('{maxWidth}', '1072'), headers={'user-agent': reader})
        await _prefetch_settled()
        check(
            'the stream link serves its pages, and Kavita hears of the one read',
            r.status_code == 200
            and r.headers.get('content-type') == 'image/png'
            and KAVITA_STREAM['saved'] == [(41, 3)],
            f'status={r.status_code} {KAVITA_STREAM["saved"]}',
        )
        check('and it reads the pages after it ahead, up to the last', read_ahead() == [3, 4, 5], f'{read_ahead()}')
        tok = encode_token(f'{up}/api/opds/{SEAL_KEY}/image?{query}')
        r = await c.get(f'/{prof}/p/{tok}', params={'page': '3', 'maxWidth': '1072', 'count': '6'})
        await _prefetch_settled()
        check(
            'it asks Kavita for exactly the URL the feed linked, so a token link to those pages finds them cached',
            r.status_code == 200 and read_ahead() == [3, 4, 5],
            f'status={r.status_code} {read_ahead()}',
        )
        found = await _koreader_last_page(c, link)
        check(
            "KOReader's own lookup through the link finds the page read last, so a plain Page stream opens on it",
            found == 3,
            f'{found}',
        )
        kavita._kavita._token, kavita._kavita._token_at = 'lapsed', time.monotonic()
        again = await _koreader_last_page(c, link)
        check('a sign-in Kavita has let lapse is renewed for the lookup', again == 3, f'{again}')
        server = re.search(r'(.+)/api', stream_link(503))
        failing = server.group(1) if server else f'http://proxy.test/{prof}'
        try:
            r = await c.get(f'{failing}/api/Reader/get-progress?chapterId=503', headers={'Authorization': 'Bearer x'})
            status = r.status_code
        except Exception as exc:
            status = f'escaped: {type(exc).__name__}'
        check("a Kavita failing the lookup is Inksetter's 502, not its own 5xx", status == 502, f'status={status}')
        asked = len(KAVITA_API['asked'])
        for chapter in ('4x1', '12345678901'):
            r = await _get(c, f'{failing}/api/Reader/get-progress', params={'chapterId': chapter})
            check(
                f'a lookup of chapter {chapter!r} is refused without asking Kavita',
                r.status_code == 400 and len(KAVITA_API['asked']) == asked,
                f'status={r.status_code} {KAVITA_API["asked"][asked:]}',
            )
    with _catalog(kavita, f'{up}/api/opds/WrongKey'), mock.patch.object(kavita, '_kavita', kavita._Kavita()):
        refused = await _koreader_last_page(c, link)
    check(
        'a Kavita that refuses Inksetter leaves KOReader on the first page, not with an answer it cannot read',
        refused == 0,
        f'{refused}',
    )
    found = await _koreader_last_page(c, plain)
    check("and KOReader's lookup finds nothing in a plain link, as before", found == 0, f'{found}')


def _meguru_redacted(url: str) -> str:
    out = re.sub(r'(/opds/)[^/?]+', r'\1<redacted>', url)
    return re.sub(r'([?&]apiKey=)[^&#]*', r'\1<redacted>', out)


def _meguru_restored(template: str, root: str) -> str:
    at, found = template.find('<redacted>'), root.find('/opds/')
    key = re.match(r'[^/?]+', root[found + len('/opds/') :]) if found >= 0 else None
    origin = re.match(r'[A-Za-z][A-Za-z0-9+.-]*://[^/]+', root)
    if at < 0 or not key or key.group(0) == '<redacted>' or not origin:
        return template
    return template.replace('<redacted>', key.group(0)) if template[:at].startswith(origin.group(0)) else template


def _meguru_param(url: str, name: str) -> str | None:
    found = re.search(f'&{name}=([^&]*)', '&' + url.partition('#')[0].partition('?')[2])
    return (found.group(1) or None) if found else None


def _meguru_series(body: bytes) -> tuple[str | None, list[dict]]:
    from lxml import etree

    atom = '{http://www.w3.org/2005/Atom}'
    feed = etree.fromstring(body)
    author = feed.find(f'{atom}author')
    signed = ' '.join(author.findtext(f'{atom}{tag}') or '' for tag in ('name', 'uri')) if author is not None else ''
    items = []
    for chapter in feed.iter(f'{atom}entry'):
        for link in chapter.iter(f'{atom}link'):
            attrs = {k.rpartition('}')[2]: v for k, v in link.attrib.items()}
            if link.get('rel') == PSE_REL and '{pageNumber}' in link.get('href', '') and 'count' in attrs:
                template = link.get('href')
                items.append(
                    {
                        'template': template,
                        'item_key': _meguru_param(template, 'chapterId'),
                        'series': _meguru_param(template, 'seriesId'),
                        'last_read': attrs.get('lastRead'),
                    }
                )
    return ('kavita' if 'kavita' in signed.lower() else None), items


async def check_kavita_mirror(c) -> None:
    from inksetter import kavita

    up = 'http://127.0.0.1:8899'
    prof = 'kobo-clara-hd-2e-bw'
    keyed = f'{up}/api/opds/{SEAL_KEY}/feed'
    reader = 'KOReader/2025.10 (https://koreader.rocks/) LuaSocket/3.1.0'
    mirror = f'http://proxy.test/{prof}/api/opds/inksetter'
    catalog = f'http://proxy.test/{prof}/catalog'
    stream = f'{up}/api/opds/{SEAL_KEY}/image?libraryId=1&seriesId=2&volumeId=3&chapterId=41&pageNumber={{pageNumber}}'
    strip = _strip_profile()
    KAVITA_STREAM.update(fetched=[], saved=[], lag=0.0)

    async def landing() -> str:
        return (await c.get('/', headers={'accept': 'text/html'})).text

    from inksetter import komga

    with _catalog(komga, f'{up}/opds/v1.2'):
        check(
            'without a Kavita or Komga catalog the root page shows the plain catalog URL',
            f'/{prof}/catalog</code>' in await landing(),
        )
    r = await _get(c, f'{catalog}/series/2')
    check('and the catalog has no Kavita paths under it', r.status_code == 404, f'status={r.status_code}')
    r = await _get(c, f'{catalog}/')
    plain = (await c.get(catalog)).text
    check(
        'but a catalog URL ending in a slash still opens the catalog',
        r.status_code == 200 and r.text == plain,
        f'status={r.status_code}',
    )
    r = await _get(c, f'{mirror}/image', params={'seriesId': '2', 'chapterId': '41', 'pageNumber': '1'})
    check('nor does a Kavita-shaped stream link serve a page', r.status_code == 404, f'status={r.status_code}')

    with _catalog(kavita, keyed), _catalog(app_mod, keyed), mock.patch.object(kavita, '_kavita', kavita._Kavita()):
        shown = await landing()
        check(
            'from Kavita the root page shows the Kavita-shaped root as the catalog URL',
            f'/{prof}/api/opds/inksetter</code>' in shown and f'/{prof}/catalog</code>' not in shown,
        )
        root = await _get(c, mirror)
        same = (await c.get(catalog)).text
        check(
            'and that root serves the catalog itself, with no key in it',
            root.status_code == 200 and root.text == same and SEAL_KEY not in root.text,
            f'status={root.status_code}',
        )
        marker, items = '', []
        for where, conn in (('the Kavita-shaped root', mirror), ('the plain catalog URL', catalog)):
            r = await _get(c, f'{conn}/series/2')
            kind, items = _meguru_series(r.content) if r.status_code == 200 else (None, [])
            check(
                f"from {where}, Meguru's series URL serves Kavita's series feed, signed by Kavita, with no key in it",
                r.status_code == 200 and kind == 'kavita' and SEAL_KEY not in r.text,
                f'status={r.status_code} kind={kind}',
            )
            check(
                'and Meguru keys each chapter by its chapterId and finds the series in its stream link',
                [(i['item_key'], i['series']) for i in items] == [('41', '2'), ('42', '2')]
                and all(i['template'].startswith(f'{mirror}/image?') for i in items),
                f'{items}',
            )
            if not items:
                continue
            marker = _meguru_redacted(items[0]['template'])
            restored = _meguru_restored(marker, conn)
            page = restored.replace('{pageNumber}', '2').replace('{maxWidth}', '1072')
            r = await _get(c, page, headers={'user-agent': reader})
            await _prefetch_settled()
            check(
                f'a marker Meguru saved, redacted, reads its pages again from {where}',
                '<redacted>' in marker and r.status_code == 200 and r.headers.get('content-type') == 'image/png',
                f'status={r.status_code} {restored}',
            )
            _, after = _meguru_series((await c.get(f'{conn}/series/2')).content)
            check(
                "and Meguru finds the page read as the chapter's lastRead in the series feed",
                bool(after) and after[0]['last_read'] == '2',
                f'{after[:1]}',
            )
        r = await _get(c, f'{mirror}/series/2', params={'pageNumber': '2'})
        check(
            'a query on a Kavita-shaped path goes on to Kavita with it',
            r.status_code == 200 and '<title>Series 2, page 2</title>' in r.text,
            f'status={r.status_code} {r.text[:120]}',
        )
        check(
            'Meguru restores the marker from the Kavita-shaped root, and cannot from the plain one',
            bool(items)
            and _meguru_restored(marker, mirror) == items[0]['template']
            and '<redacted>' in _meguru_restored(marker, catalog),
            marker,
        )
        old = f'http://proxy.test/{prof}/p/{encode_token(stream)}/api/opds/<redacted>/image'
        r = await _get(c, old, params={'chapterId': '41', 'page': '1', 'maxWidth': '1072', 'count': '6'})
        check(
            "a marker Meguru saved from 0.3.1's stream link, redacted, reads its pages too",
            r.status_code == 200 and r.headers.get('content-type') == 'image/png',
            f'status={r.status_code}',
        )

        odd = {
            'a second placeholder': stream.replace('chapterId=41', 'width={maxWidth}&chapterId=41'),
            'a count of its own': f'{stream}&count=9',
            'a second page number': f'{stream}&pageNumber=1',
            'another path': stream.replace('/image?', '/series/2/image?'),
            'another port': stream.replace(':8899', ':8898'),
        }
        ctx = rewrite.Ctx(prof, 'http://proxy.test', f'{up}/api/opds/{SEAL_KEY}/series/2')
        mapped = {label: rewrite.map_href(href, 'p', ctx, count=6) for label, href in odd.items()}
        check(
            'premise: the plain stream takes the Kavita-shaped link',
            rewrite.map_href(stream, 'p', ctx, count=6).startswith(f'{mirror}/image?'),
        )
        check(
            'a stream the mirror could not rebuild exactly keeps its token link: ' + ', '.join(odd),
            all(f'/{prof}/p/' in m and '/api/' not in m for m in mapped.values()),
            f'{mapped}',
        )
        for label, params in (
            ('no page number', {'seriesId': '2', 'chapterId': '41'}),
            ('two page numbers', [('chapterId', '41'), ('pageNumber', '1'), ('pageNumber', '2')]),
        ):
            r = await _get(c, f'{mirror}/image', params=params)
            check(
                f'a Kavita-shaped stream link with {label} is refused', r.status_code == 400, f'status={r.status_code}'
            )
        for label, path in (
            ('climbs out of the catalog', '/%2e%2e/%2e%2e/%2e%2e/opds/v1.2/catalog'),
            ('is a download', '/series/2/volume/3/chapter/41/download/x.cbz'),
        ):
            for base in (mirror, catalog):
                r = await _get(c, f'{base}{path}')
                check(
                    f'a path under {base.rpartition("/")[2]} that {label} is not served',
                    r.status_code == 404,
                    f'status={r.status_code}',
                )
        r = await _get(c, f'http://proxy.test/{strip.name}/api/opds/inksetter/image?chapterId=41&pageNumber=1')
        said = r.json().get('error', '') if r.status_code == 404 else ''
        check(
            'a re-cut profile refuses the Kavita-shaped stream link, and says to download the book',
            r.status_code == 404 and 'download' in said,
            f'status={r.status_code} {said!r}',
        )
        for method, route in (('POST', 'api/Plugin/authenticate'), ('GET', 'api/Reader/get-progress?chapterId=41')):
            r = await _send(c, method, f'/{strip.name}/{route}')
            check(f'and its {route.partition("?")[0]} as well', r.status_code == 404, f'status={r.status_code}')


def _raw_get(port: int, target: str) -> tuple[int, str, bytes]:
    request = (
        f'GET {target} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUser-Agent: KOReader/2025.10\r\nConnection: close\r\n\r\n'
    )
    with socket.create_connection(('127.0.0.1', port), timeout=60) as s:
        s.sendall(request.encode('latin-1'))
        out = b''
        while chunk := s.recv(1 << 16):
            out += chunk
    head, _, body = out.partition(b'\r\n\r\n')
    lines = head.decode('latin-1').split('\r\n')
    status = int(lines[0].split()[1]) if lines[0].startswith('HTTP/') else 0
    ctype = next((h.partition(':')[2].strip() for h in lines[1:] if h.lower().startswith('content-type:')), '')
    return status, ctype, body


def check_raw_redacted() -> None:
    from inksetter import kavita

    up = 'http://127.0.0.1:8899'
    prof = 'kobo-clara-hd-2e-bw'
    keyed = f'{up}/api/opds/{SEAL_KEY}/feed'
    stream = f'{up}/api/opds/{SEAL_KEY}/image?libraryId=1&seriesId=2&volumeId=3&chapterId=41&pageNumber={{pageNumber}}'
    with _catalog(kavita, keyed):
        token = encode_token(stream)
    targets = {
        'a Kavita-shaped link': f'/{prof}/api/opds/<redacted>/image?libraryId=1&seriesId=2&volumeId=3&chapterId=41'
        '&pageNumber=1&maxWidth=1072&count=6',
        "0.3.1's link": f'/{prof}/p/{token}/api/opds/<redacted>/image?chapterId=41&page=1&maxWidth=1072&count=6',
    }
    code = (
        'import sys, uvicorn\n'
        'from inksetter.app import app\n'
        'uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), http=sys.argv[2], log_level="warning")\n'
    )
    for http in ('httptools', 'h11'):
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
        env = os.environ | {
            'UPSTREAM_CATALOG': keyed,
            'CACHE_DIR': tempfile.mkdtemp(dir=TMP),
            'PREFETCH': '0',
            'OCR_ENABLED': '0',
        }
        errors = pathlib.Path(tempfile.mkdtemp(dir=TMP)) / 'stderr.txt'
        with errors.open('wb') as sink:
            proc = subprocess.Popen(
                [sys.executable, '-c', code, str(port), http], cwd=os.getcwd(), env=env, stderr=sink
            )
            try:
                ready, by = False, time.monotonic() + 90
                while not ready and proc.poll() is None and time.monotonic() < by:
                    try:
                        socket.create_connection(('127.0.0.1', port), timeout=1).close()
                        ready = True
                    except OSError:
                        time.sleep(0.2)
                check(
                    f'premise: the app comes up under uvicorn with {http}',
                    ready,
                    errors.read_text(errors='replace')[-200:],
                )
                for label, target in targets.items() if ready else ():
                    try:
                        status, ctype, body = _raw_get(port, target)
                    except OSError as exc:
                        status, ctype, body = 0, f'{type(exc).__name__}', b''
                    check(
                        f'under {http}, {label} with a raw <redacted> in its path, as Meguru sends it, serves its page',
                        status == 200 and ctype == 'image/png' and body.startswith(b'\x89PNG\r\n\x1a\n'),
                        f'status={status} {ctype}',
                    )
            finally:
                proc.terminate()
                proc.wait(15)


def _meguru_komga_feed(body: bytes, base_url: str) -> tuple[str | None, list[dict]]:
    from urllib.parse import urljoin

    atom = '{http://www.w3.org/2005/Atom}'
    feed = etree.fromstring(body)
    author = feed.find(f'{atom}author')
    signed = ' '.join(author.findtext(f'{atom}{tag}') or '' for tag in ('name', 'uri')) if author is not None else ''
    items = []
    for book in feed.iter(f'{atom}entry'):
        for link in book.iter(f'{atom}link'):
            attrs = {k.rpartition('}')[2]: v for k, v in link.attrib.items()}
            template = urljoin(base_url, link.get('href') or '')
            if link.get('rel') != PSE_REL or '{pageNumber}' not in template or 'count' not in attrs:
                continue
            key = re.search(r'/books/([^/]+)/pages/', template)
            if key:
                items.append({'template': template, 'item_key': key.group(1), 'last_read': attrs.get('lastRead')})
            break
    return ('komga' if 'komga' in signed.lower() else None), items


def _meguru_komga_kind(template: str) -> str | None:
    komga = all(needle in template for needle in ('/opds/', '/books/', '/pages/{pageNumber}'))
    kavita = 'chapterId=' in template
    return 'komga' if komga and not kavita else 'kavita' if kavita and not komga else None


def _meguru_komga_series(feed_url: str) -> str | None:
    found = re.search(r'/series/([^/?]+)', feed_url)
    return found.group(1) if found else None


def _meguru_komga_catalog(conn: str, series: str) -> str:
    return f'{re.sub(r"/catalog$", "", re.sub(r"/+$", "", conn))}/series/{series}'


def _meguru_komga_rest(template: str) -> tuple[str, str] | None:
    found = re.match(r'(.*)/opds/v1\.2/books/([^/]+)/pages/', template)
    return (found.group(1), found.group(2)) if found else None


def _meguru_komga_cover(base_url: str) -> str | None:
    found = re.match(r'(.*)/opds/v1\.2/series/([^/?]+)', base_url)
    return f'{found.group(1)}/api/v1/series/{found.group(2)}/thumbnail' if found else None


async def check_komga_mirror(c) -> None:
    from inksetter import komga

    prof = 'kobo-clara-hd-2e-bw'
    strip = _strip_profile()
    catalog = f'{KOMGA}/catalog'
    codex = 'http://127.0.0.1:8899/opds/v1.2'
    shaped = f'http://proxy.test/{prof}/opds/v1.2/catalog'
    plain = f'http://proxy.test/{prof}/catalog'
    auth = {'authorization': KOMGA_AUTH}
    reader = 'KOReader/2025.10 (https://koreader.rocks/) LuaSocket/3.1.0'
    stream = f'{KOMGA}/books/0B1/pages/{{pageNumber}}'
    for seen in KOMGA_SEEN.values():
        seen.clear() if isinstance(seen, list) else None
    KOMGA_SEEN['files'] = 0

    for label, url, want in (
        ('a Komga catalog', 'http://komga:25600/opds/v1.2/catalog', 'http://komga:25600/opds/v1.2'),
        ('a Komga behind a path prefix', 'https://host/komga/opds/v1.2/catalog', 'https://host/komga/opds/v1.2'),
        ('a Komga URL with a login in it', 'http://u:pw@komga:25600/opds/v1.2/catalog', ''),
        ('a Codex catalog', 'http://codex:9810/opds/v1.2', ''),
        ('a Kavita catalog', f'http://kavita:5000/api/opds/{SEAL_KEY}', ''),
        ('a feed under the catalog', 'http://komga:25600/opds/v1.2/catalog/more', ''),
        ('a catalog of another scheme', 'ftp://komga:25600/opds/v1.2/catalog', ''),
    ):
        with _catalog(komga, url):
            got = komga.opds_root()
        check(f'the Komga root of {label} is {want or "none"}', got == want, got)

    def proxied(body: bytes, base: str, upstream: str) -> list[str]:
        with _catalog(komga, upstream):
            out = rewrite.rewrite_atom(body, rewrite.Ctx(prof, 'http://proxy.test', base), 'image/png')
        return [h.decode().replace('&amp;', '&') for h in re.findall(rb'href="([^"]*)"', out)]

    signed = _komga_series('0S1').body
    unsigned = signed.replace(KOMGA_SIGNED.encode(), b'')
    KOMGA_SEEN['series'].clear()
    mirrored = proxied(signed, f'{KOMGA}/series/0S1', catalog)
    check(
        "from Komga, a feed's own links and its stream links take Komga's paths under the profile, with no token",
        f'http://proxy.test/{prof}/opds/v1.2/series/0S1' in mirrored
        and f'http://proxy.test/{prof}/opds/v1.2/series/0S1?page=1' in mirrored
        and f'http://proxy.test/{prof}/opds/v1.2/books/0B1/pages/{{pageNumber}}?maxWidth={{maxWidth}}&count=6'
        in mirrored
        and f'http://proxy.test/{prof}/opds/v1.2/books/0B2/pages/{{pageNumber}}?convert=jpeg&maxWidth={{maxWidth}}&count=6'
        in mirrored,
        f'{mirrored}',
    )
    check(
        'while its covers and downloads keep their token links',
        sum(f'/{prof}/img/' in h for h in mirrored) == 2 and sum(f'/{prof}/dl/' in h for h in mirrored) == 2,
        f'{mirrored}',
    )
    for label, body, upstream in (
        ('a feed that does not sign itself Komga', unsigned, catalog),
        ('a Komga feed on a catalog not shaped as Komga', signed, codex),
        ('a Komga feed on a catalog URL with a login in it', signed, catalog.replace('//', '//u:pw@', 1)),
    ):
        hrefs = proxied(body, f'{KOMGA}/series/0S1', upstream)
        check(
            f'{label} keeps its token links',
            not any('/opds/' in h for h in hrefs) and sum(f'/{prof}/p/' in h for h in hrefs) == 2,
            f'{hrefs}',
        )

    async def landing() -> str:
        return (await c.get('/', headers={'accept': 'text/html'})).text

    with _catalog(komga, catalog), _catalog(app_mod, catalog):
        shown = await landing()
    check(
        'from Komga the root page shows the Komga-shaped root as the catalog URL',
        f'/{prof}/opds/v1.2/catalog</code>' in shown and f'/{prof}/catalog</code>' not in shown,
    )
    check(
        'which Meguru needs to build a series cover for a book found in an aggregate feed',
        _meguru_komga_cover(_meguru_komga_catalog(shaped, '0S1')) is not None
        and _meguru_komga_cover(_meguru_komga_catalog(plain, '0S1')) is None,
    )

    with _catalog(komga, codex), _catalog(app_mod, codex):
        shown = await landing()
        check('without a Komga catalog the root page shows the plain catalog URL', f'/{prof}/catalog</code>' in shown)
        for method, path, label in (
            ('GET', '/opds/v1.2/catalog', 'the Komga-shaped root'),
            ('GET', '/series/0S1', "Meguru's series URL from the plain catalog"),
            ('GET', '/opds/v1.2/books/0B1/pages/1', 'a Komga-shaped stream link'),
            ('PATCH', '/api/v1/books/0B1/read-progress', 'a progress report'),
            ('GET', '/api/v1/books/0B1', 'a book lookup'),
            ('GET', '/api/v1/series/0S1/thumbnail', 'a series cover'),
        ):
            r = await _send(c, method, f'/{prof}{path}', headers=auth, content=b'{"page":1}')
            check(f'and {label} is not served', r.status_code == 404, f'status={r.status_code}')
        check(
            'nor is Komga asked anything',
            not KOMGA_SEEN['pages'] and not KOMGA_SEEN['api'] and not KOMGA_SEEN['series'],
            f'{KOMGA_SEEN}',
        )

    with _catalog(komga, catalog), _catalog(app_mod, catalog):
        items, series, latest = [], '', ''
        for where, conn in (('the Komga-shaped root', shaped), ('the plain catalog URL', plain)):
            r = await _get(c, conn)
            kind, _ = _meguru_komga_feed(r.content, conn) if r.status_code == 200 else (None, [])
            nav = (
                [
                    link.get('href')
                    for link in etree.fromstring(r.content).iter('{http://www.w3.org/2005/Atom}link')
                    if link.get('rel') == 'subsection'
                ]
                if r.status_code == 200
                else []
            )
            series, latest = [*nav, '', ''][:2]
            check(
                f'from {where}, Meguru knows the catalog for Komga and finds the series id in its feed URL',
                kind == 'komga' and _meguru_komga_series(series) == '0S1',
                f'status={r.status_code} kind={kind} {nav}',
            )
            r = await _get(c, series)
            _, items = _meguru_komga_feed(r.content, series) if r.status_code == 200 else (None, [])
            check(
                "and keys each book by the id in its stream link, which it knows for Komga's",
                [i['item_key'] for i in items] == ['0B1', '0B2']
                and all(_meguru_komga_kind(i['template']) == 'komga' for i in items),
                f'status={r.status_code} {items}',
            )
            walk = _meguru_komga_catalog(conn, '0S1')
            r = await _get(c, walk)
            _, again = _meguru_komga_feed(r.content, walk) if r.status_code == 200 else (None, [])
            check(
                f"for next and previous, Meguru's series URL from {where} serves the same books",
                [i['item_key'] for i in again] == ['0B1', '0B2'],
                f'{walk} status={r.status_code}',
            )
        r = await _get(c, f'{series}?page=1')
        _, more = _meguru_komga_feed(r.content, series) if r.status_code == 200 else (None, [])
        check(
            "a query on a Komga-shaped path goes on to Komga with it, so Meguru's walk reaches the next page",
            [i['item_key'] for i in more] == ['0B3'] and KOMGA_SEEN['series'][-1:] == [('0S1', 1)],
            f'status={r.status_code} {KOMGA_SEEN["series"][-1:]}',
        )

        if items:
            KOMGA_SEEN['pages'].clear()
            page = items[0]['template'].replace('{pageNumber}', '2').replace('{maxWidth}', '1072')
            r = await _get(c, page, headers={'user-agent': reader})
            await _prefetch_settled()
            check(
                'the stream link serves its pages, rendered for the panel',
                r.status_code == 200 and r.headers.get('content-type') == 'image/png',
                f'status={r.status_code}',
            )
            asked = [p for p in KOMGA_SEEN['pages'] if p[1] == 2]
            check(
                'and asks Komga for exactly the URL the feed linked',
                asked == [('0B1', 2, '')] and sorted(p[1] for p in KOMGA_SEEN['pages']) == [2, 3, 4],
                f'{KOMGA_SEEN["pages"]}',
            )
            r = await _get(
                c, f'/{prof}/p/{encode_token(stream)}', params={'page': '2', 'maxWidth': '1072', 'count': '6'}
            )
            await _prefetch_settled()
            check(
                'so a token link to the same page finds it cached',
                r.status_code == 200 and [p for p in KOMGA_SEEN['pages'] if p[1] == 2] == asked,
                f'status={r.status_code} {KOMGA_SEEN["pages"]}',
            )
            page = items[1]['template'].replace('{pageNumber}', '1').replace('{maxWidth}', '1072')
            r = await _get(c, page)
            await _prefetch_settled()
            check(
                "a stream link with Komga's own query keeps it, and only it",
                r.status_code == 200 and ('0B2', 1, 'convert=jpeg') in KOMGA_SEEN['pages'],
                f'status={r.status_code} {KOMGA_SEEN["pages"]}',
            )

            rest = _meguru_komga_rest(items[0]['template'])
            check(
                'premise: Meguru finds the server and the book in the stream link',
                rest == (f'http://proxy.test/{prof}', '0B1'),
                f'{rest}',
            )
            report = f'http://proxy.test/{prof}/api/v1/books/0B1/read-progress'
            json_type = {'content-type': 'application/json'}
            r = await _send(c, 'PATCH', report, content=b'{"page":3}', headers={**auth, **json_type})
            check(
                "Meguru's progress report reaches Komga as JSON, with the reader's credentials",
                r.status_code == 204 and KOMGA_SEEN['progress'][-1:] == [('0B1', {'page': 3}, KOMGA_AUTH)],
                f'status={r.status_code} {KOMGA_SEEN["progress"]}',
            )
            r = await _get(c, series)
            _, after = _meguru_komga_feed(r.content, series) if r.status_code == 200 else (None, [])
            check(
                'and the series feed then has the book read to there',
                bool(after) and after[0]['last_read'] == '3',
                f'{after[:1]}',
            )
            r = await _send(c, 'PATCH', report, content=b'{"page":5,"completed":true}', headers={**auth, **json_type})
            check(
                'a report that the book is completed goes on too',
                r.status_code == 204 and KOMGA_SEEN['progress'][-1][1] == {'page': 5, 'completed': True},
                f'status={r.status_code}',
            )
            r = await _send(c, 'PATCH', report, content=b'{"page":3}', headers=json_type)
            check(
                "without credentials, Komga's 401 comes back with its challenge",
                r.status_code == 401 and r.headers.get('www-authenticate') == 'Basic realm="Realm"',
                f'status={r.status_code} {dict(r.headers)}',
            )
            for raw in (
                b'',
                b'not json',
                b'[3]',
                b'{}',
                b'{"page":0}',
                b'{"page":"3"}',
                b'{"page":true}',
                b'{"page":3.0}',
                b'{"completed":1}',
                b'{"page":3,"bookId":"0B2"}',
                b'{"page":3}' + b' ' * 1100,
            ):
                asked = len(KOMGA_SEEN['api'])
                r = await _send(c, 'PATCH', report, content=raw, headers={**auth, **json_type})
                check(
                    f'a progress report of {raw[:24]!r} is refused without asking Komga',
                    r.status_code == 400 and len(KOMGA_SEEN['api']) == asked,
                    f'status={r.status_code} {KOMGA_SEEN["api"][asked:]}',
                )
            r = await _send(c, 'PATCH', report.replace('0B1', '0FAIL'), content=b'{"page":3}', headers=auth)
            check("a Komga failing the report is Inksetter's 502", r.status_code == 502, f'status={r.status_code}')
            r = await _send(c, 'PATCH', report.replace('0B1', '0PROXY'), content=b'{"page":3}', headers=auth)
            check(
                "an outbound proxy asking for credentials is Inksetter's 502, as on every other route",
                r.status_code == 502,
                f'status={r.status_code}',
            )
            read = []

            async def flood():
                for _ in range(4096):
                    read.append(1)
                    yield b' ' * 1024

            r = await _send(c, 'PATCH', report, content=flood(), headers={**auth, **json_type})
            check(
                'a progress report of 4 MB is refused having read no more than 2 KB of it',
                r.status_code == 400 and len(read) <= 2,
                f'status={r.status_code} read={len(read)} KB',
            )

        r = await _get(c, latest)
        _, aggregate = _meguru_komga_feed(r.content, latest) if r.status_code == 200 else (None, [])
        check(
            'premise: an aggregate feed names no series in its URL',
            bool(aggregate) and _meguru_komga_series(latest) is None,
            f'{latest} {aggregate}',
        )
        rest = _meguru_komga_rest(aggregate[0]['template']) if aggregate else None
        lookup = f'{rest[0]}/api/v1/books/{rest[1]}' if rest else f'http://proxy.test/{prof}/api/v1/books/0B1'
        r = await _get(c, lookup, headers=auth)
        book = r.json() if r.status_code == 200 else {}
        check(
            "Meguru's lookup of a book from it answers Komga's own record, with the series",
            book.get('seriesId') == '0S1' and book.get('seriesTitle') == 'Komga Series' and book.get('id') == '0B1',
            f'status={r.status_code} {book}',
        )
        r = await _get(c, lookup)
        check(
            "and without credentials, Komga's 401 with its challenge",
            r.status_code == 401 and r.headers.get('www-authenticate') == 'Basic realm="Realm"',
            f'status={r.status_code}',
        )
        r = await _get(c, lookup.replace('0B1', '0FEED'), headers=auth)
        check('a lookup that Komga answers with a feed is refused', r.status_code == 502, f'status={r.status_code}')

        cover = _meguru_komga_cover(series)
        r = await _get(c, cover or f'http://proxy.test/{prof}/api/v1/series/0S1/thumbnail', headers=auth)
        asked = KOMGA_SEEN['api'][-1:]
        thumb = encode_token('http://127.0.0.1:8899/komga/api/v1/series/0S1/thumbnail')
        same = await _get(c, f'/{prof}/img/{thumb}', headers=auth)
        check(
            "Meguru's series cover, built from the series feed, serves Komga's series thumbnail rendered as a cover",
            cover == f'http://proxy.test/{prof}/api/v1/series/0S1/thumbnail'
            and r.status_code == 200
            and r.headers.get('content-type') == profiles.cover_for(profiles.PROFILES[prof]).mime
            and r.content == same.content
            and asked == [('cover', '0S1')],
            f'{cover} status={r.status_code} {r.headers.get("content-type")} {asked}',
        )

        ctx = rewrite.Ctx(prof, 'http://proxy.test', f'{KOMGA}/series/0S1', komga=KOMGA)
        check(
            'premise: the plain stream and series feed take the Komga-shaped links',
            '/opds/v1.2/books/' in rewrite.map_href(stream, 'p', ctx, count=6)
            and '/opds/v1.2/series/' in rewrite.map_href(f'{KOMGA}/series/0S1?page=1', 'f', ctx),
        )
        odd = {
            'a second placeholder': f'{stream}?width={{maxWidth}}',
            'a count of its own': f'{stream}?count=9',
            'a maxWidth of its own': f'{stream}?convert=jpeg&maxWidth=9',
            'another port': stream.replace(':8899', ':8898'),
            'another path': stream.replace('/pages/', '/pages/x/'),
            'a suffix': f'{stream}.jpg',
            'a path outside the root': stream.replace('/komga/opds/', '/opds/'),
            'an odd book id': stream.replace('0B1', '0B.1'),
            'a fragment': f'{stream}#x',
            'another scheme': stream.replace('http://', 'https://'),
        }
        mapped = {label: rewrite.map_href(href, 'p', ctx, count=6) for label, href in odd.items()}
        check(
            'a stream the mirror could not rebuild exactly keeps its token link: ' + ', '.join(odd),
            all(f'/{prof}/p/' in m and '/opds/' not in m for m in mapped.values()),
            f'{mapped}',
        )
        odd = {
            'a download': f'{KOMGA}/books/0B1/file/v.cbz',
            'a climb out of the root': f'{KOMGA}/series/../../api/v1/books/0B1',
            'an escaped letter': f'{KOMGA}/series/%30S1',
            'a placeholder': f'{KOMGA}/series/{{id}}',
            'a fragment': f'{KOMGA}/series/0S1#top',
            'another scheme': f'{KOMGA}/series/0S1'.replace('http://', 'https://'),
            'another port': f'{KOMGA}/series/0S1'.replace(':8899', ':8898'),
            'a path outside the root': 'http://127.0.0.1:8899/komga/api/v1/books/0B1',
        }
        mapped = {label: rewrite.map_href(href, 'f', ctx) for label, href in odd.items()}
        check(
            'a feed link the mirror could not serve exactly keeps its token link: ' + ', '.join(odd),
            all(f'/{prof}/f/' in m and '/opds/' not in m for m in mapped.values()),
            f'{mapped}',
        )

        for label, path in (
            ('climbs out of the root', '/opds/v1.2/%2e%2e/%2e%2e/api/v1/books/0B1'),
            ('climbs out from the series URL', '/series/%2e%2e/%2e%2e/api/v1/books/0B1'),
            ('is a download', '/opds/v1.2/books/0B1/file/v.cbz'),
            ('is a download with a matrix parameter', '/opds/v1.2/books/0B1/file;x/v.cbz'),
            ('is a download with an escaped one', '/opds/v1.2/books/0B1/file%3Bx/v.cbz'),
            ('names an odd book', '/opds/v1.2/books/0B.1/pages/1'),
            ('looks up an odd book', '/api/v1/books/0B.1'),
            ('asks for an odd series cover', '/api/v1/series/0S.1/thumbnail'),
        ):
            before = (len(KOMGA_SEEN['api']), KOMGA_SEEN['files'], len(KOMGA_SEEN['pages']))
            r = await _get(c, f'/{prof}{path}', headers=auth)
            now = (len(KOMGA_SEEN['api']), KOMGA_SEEN['files'], len(KOMGA_SEEN['pages']))
            check(
                f'a path that {label} is not served, nor asked of Komga',
                r.status_code == 404 and now == before,
                f'status={r.status_code}',
            )
        for rest in ('..;/..;/api/v1/books/0B1', 'books/0B1/file;x/v.cbz'):
            try:
                komga.mirror_feed(rest)
                said = 200
            except komga.UpstreamError as exc:
                said = exc.status
            check(f'the mirror refuses {rest}, as Komga would read its segments', said == 404, f'{said}')
        before = len(KOMGA_SEEN['api'])
        r = await _send(c, 'PATCH', f'/{prof}/api/v1/books/0B.1/read-progress', content=b'{"page":1}', headers=auth)
        check('a report on an odd book is refused unasked', r.status_code == 404 and len(KOMGA_SEEN['api']) == before)

        r = await _get(c, f'/{strip.name}/opds/v1.2/books/0B1/pages/1')
        said = r.json().get('error', '') if r.status_code == 404 else ''
        check(
            'a re-cut profile refuses the Komga-shaped stream link, and says to download the book',
            r.status_code == 404 and 'download' in said,
            f'status={r.status_code} {said!r}',
        )
        before = len(KOMGA_SEEN['api'])
        for method, route in (('PATCH', 'api/v1/books/0B1/read-progress'), ('GET', 'api/v1/books/0B1')):
            r = await _send(c, method, f'/{strip.name}/{route}', content=b'{"page":1}', headers=auth)
            check(f'and its {method} {route} as well', r.status_code == 404, f'status={r.status_code}')
        check('without asking Komga', len(KOMGA_SEEN['api']) == before, f'{KOMGA_SEEN["api"][before:]}')
        r = await _get(c, f'/{strip.name}/opds/v1.2/series/0S1')
        hrefs = re.findall(r'href="([^"]*)"', r.text) if r.status_code == 200 else []
        check(
            "while its feeds still take Komga's paths, with no stream link in them",
            f'http://proxy.test/{strip.name}/opds/v1.2/series/0S1?page=1' in hrefs
            and not any('/pages/' in h for h in hrefs),
            f'status={r.status_code} {hrefs}',
        )


def _koreader_md5(data: bytes) -> str:
    import hashlib

    h = hashlib.md5()
    for i in range(-1, 11):
        at = (1024 << (2 * i) % 32) & 0xFFFFFFFF
        if at >= len(data):
            break
        h.update(data[at : at + 1024])
    return h.hexdigest()


def _page_names(blob: bytes) -> list[str]:
    z = zipfile.ZipFile(io.BytesIO(blob))
    return [n for n in z.namelist() if n.lower().endswith(_PAGE_SUFFIXES)]


_MUPDF_PAGES = frozenset(
    '.bmp .gif .hdp .j2k .jb2 .jbig2 .jp2 .jpeg .jpg .jpx .jxr .pam .pbm .pgm .pkm .png .pnm .ppm .psd .tif .tiff .wdp'
    ' .webp'.split()
)


def _mupdf_order(a: str, b: str) -> int:
    s, t = a.encode(), b.encode()
    i = j = 0
    while i < len(s) or j < len(t):
        c, d = (s[i] if i < len(s) else 0), (t[j] if j < len(t) else 0)
        if 48 <= c <= 57 and 48 <= d <= 57:
            x = y = 0
            while i < len(s) and 48 <= s[i] <= 57:
                x, i = x * 10 + s[i] - 48, i + 1
            while j < len(t) and 48 <= t[j] <= 57:
                y, j = y * 10 + t[j] - 48, j + 1
        else:
            x, y = (c - 32 if 97 <= c <= 122 else c), (d - 32 if 97 <= d <= 122 else d)
            i, j = i + 1, j + 1
        if x != y:
            return -1 if x < y else 1
    return 0


def _reader_pages(blob: bytes) -> list[str]:
    names = zipfile.ZipFile(io.BytesIO(blob)).namelist()
    pages = [n for n in names if '.' in n and n[n.rfind('.') :].lower() in _MUPDF_PAGES]
    return sorted(pages, key=functools.cmp_to_key(_mupdf_order))


def check_junk_entries() -> None:
    p = profiles.PROFILES['kobo-clara-hd-2e-bw']
    apple = b'\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X        ' + bytes(64)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        z.writestr('001.jpg', fake_page(0))
        z.writestr('002.tif', pyvips.Image.new_from_buffer(fake_page(1), '').tiffsave_buffer())
        z.writestr('./003.jpg', fake_page(2))
        z.writestr('._001.jpg', apple)
        z.writestr('__MACOSX/._002.tif', apple)
        z.writestr('__MACOSX/Vol/._003.jpg', apple)
        z.writestr('.thumbs/001.jpg', fake_page(0))
        z.writestr('.DS_Store', b'\x00\x00\x00\x01Bud1')
        z.writestr('Thumbs.db', b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1')
        z.writestr('Vol/desktop.ini', b'[.ShellClassInfo]\r\n')
        z.writestr('notes.txt', b'scanned by someone')
    src = buf.getvalue()
    shown = _reader_pages(src)
    check(
        'premise: as the archive came, MuPDF counts its junk among the pages, some of it ahead of page 1',
        len(shown) == 7 and shown.index('._001.jpg') < shown.index('001.jpg'),
        f'{shown}',
    )
    sources: list[int] = []
    out = b''.join(cbz.repack_iter(io.BytesIO(src), p, 2, sources=sources))
    names = sorted(zipfile.ZipFile(io.BytesIO(out)).namelist())
    check(
        'macOS and Windows system files are left out of a download',
        names == ['0001.png', '0002.png', '0003.png', 'notes.txt'],
        f'{names}',
    )
    check(
        'so the pages KOReader shows are the pages written, the TIFF one rendered among them, in order',
        _reader_pages(out) == ['0001.png', '0002.png', '0003.png'],
        f'{_reader_pages(out)}',
    )
    check('and progress sync counts the same pages', sources == [1, 2, 3], f'{sources}')

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        z.writestr('001.jpg', fake_page(0))
        z.writestr('002.psd', b'8BPS\x00\x01' + bytes(40))
        z.writestr('003.jpg', fake_page(2))
    kept: list[int] = []
    out = b''.join(cbz.repack_iter(io.BytesIO(buf.getvalue()), p, 2, sources=kept))
    check(
        'a page in a format only the reader opens keeps its place and its number',
        _reader_pages(out) == ['0001.png', '0002.psd', '0003.png'] and kept == [1, 2, 3],
        f'{_reader_pages(out)} {kept}',
    )


async def check_kosync(c) -> None:
    from inksetter import kavita, kosync
    from inksetter.opds import upstream as opds_upstream

    up = 'http://127.0.0.1:8899'
    keyed = f'{up}/api/opds/{SEAL_KEY}'
    prof = 'kobo-clara-hd-2e-bw'
    books = app_mod.books

    def held() -> list:
        return sorted(books.root.glob('*.json')) if books.root.exists() else []

    def answer(r) -> dict:
        try:
            got = r.json()
        except ValueError:
            return {}
        return got if isinstance(got, dict) else {}

    read = []

    async def flood():
        for _ in range(4096):
            read.append(1)
            yield b' ' * 1024

    with mock.patch.object(app_mod, 'KOSYNC_MAX', 16 << 10):
        r = await _send(
            c, 'PUT', '/kosync/syncs/progress', content=flood(), headers={'content-type': 'application/json'}
        )
    check(
        'a progress push of 4 MB is refused having read no more than one chunk past its bound',
        r.status_code == 400 and len(read) <= 17,
        f'status={r.status_code} read={len(read)} KB of a 16 KB bound',
    )

    rng = np.random.default_rng(11)
    for size in (0, 1, 1023, 1024, 1025, 5000, 70_000, 300_000, 1_100_000, 4_200_000):
        data = rng.integers(0, 256, size, dtype=np.uint8).tobytes()
        streamed = kosync.Digest()
        at = 0
        while at < size:
            step = int(rng.integers(1, 200_000))
            streamed.feed(data[at : at + step])
            at += step
        want = _koreader_md5(data)
        got = (streamed.hexdigest(), kosync.file_md5(io.BytesIO(data)))
        check(f'a file of {size} bytes hashes as KOReader hashes it, streamed and read', got == (want, want), f'{got}')

    pages = [0, 1, 2, 3, 4]
    check(
        'a page past the prepended cover is the source page before it',
        [kosync.to_source(pages, k) for k in (1, 2, 3, 5, 9, 0)] == [1, 1, 2, 4, 4, 1],
        f'{[kosync.to_source(pages, k) for k in (1, 2, 3, 5, 9, 0)]}',
    )
    check(
        'and a source page comes back as the first page made from it, not the cover',
        [kosync.from_source(pages, s) for s in (1, 2, 4, 7, 0)] == [2, 3, 5, 5, 1],
        f'{[kosync.from_source(pages, s) for s in (1, 2, 4, 7, 0)]}',
    )
    cut = [1, 1, 1, 2, 2, 3]
    check(
        'a webtoon page maps to the slice it starts in, and a slice to its first page',
        [kosync.to_source(cut, k) for k in range(1, 7)] == [1, 1, 1, 2, 2, 3]
        and [kosync.from_source(cut, s) for s in (1, 2, 3)] == [1, 4, 6],
    )
    gappy = [0, 1, 1, 3, 3, 5]
    landed = [kosync.from_source(gappy, s) for s in (2, 4)], kosync.from_source([1, 2, 3], 0)
    check(
        'a slice that starts no page of its own comes back as the page it lies on, not the one after it',
        landed == ([3, 5], 1),
        f'{landed}',
    )
    check(
        'a page pushed from this file comes back as itself, not the first page of its slice',
        kosync.page_for({'pages': cut, 'pushed': [5, 2]}, 2) == 5
        and kosync.page_for({'pages': cut, 'pushed': [5, 2]}, 3) == 6,
    )

    before = held()
    sent = _RANGED['bytes']
    plain = await c.get(f'/{prof}/dl/{encode_token(f"{up}/opds/v1.2/ranged/file.cbz")}')
    plain_bytes = _RANGED['bytes'] - sent
    check('premise: a download from a catalog that is not Kavita works', plain.content[:4] == b'PK\x03\x04')
    check('and records nothing for progress sync', held() == before, f'{len(held()) - len(before)} new')
    r = await c.get('/kosync/users/auth')
    check('progress sync without Kavita is a 404', r.status_code == 404, f'status={r.status_code}')

    source = _koreader_md5(_RANGED_BODY)
    KOSYNC.update(files={source.upper(): 4}, progress={}, calls=[])
    cover = f'{up}/opds/v1.2/books/7/pages/100'
    with _catalog(kavita, keyed):
        sent = _RANGED['bytes']
        ranged = await c.get(f'/{prof}/dl/{encode_token(f"{up}/opds/v1.2/ranged/file.cbz", cover)}')
        extra = _RANGED['bytes'] - sent - plain_bytes
        spooled = await c.get(f'/{prof}/dl/{encode_token(f"{up}/opds/v1.2/norange/file.cbz")}')
        h1, h2 = _koreader_md5(ranged.content), _koreader_md5(spooled.content)
        r1, r2 = books.get(h1), books.get(h2)
        check(
            'premise: one download carries the prepended cover and the other does not',
            len(_page_names(ranged.content)) == 5 and len(_page_names(spooled.content)) == 4,
            f'{len(_page_names(ranged.content))} and {len(_page_names(spooled.content))} pages',
        )
        check(
            'a download is recorded under the hash KOReader will take of the file it got',
            r1 is not None and r2 is not None and h1 != h2,
        )
        check(
            'against the hash Kavita took of the source, read over ranges and from a spooled body alike',
            (r1 or {}).get('source') == source and (r2 or {}).get('source') == source,
            f'{(r1 or {}).get("source")} {(r2 or {}).get("source")} against {source}',
        )
        check(
            'with the source page of every page written, the cover as 0',
            (r1 or {}).get('pages') == [0, 1, 2, 3, 4] and (r2 or {}).get('pages') == [1, 2, 3, 4],
            f'{(r1 or {}).get("pages")} {(r2 or {}).get("pages")}',
        )
        check(
            'hashing the source over ranges fetches its samples alone, not whole blocks',
            0 <= extra <= 12 * 1024,
            f'{extra} bytes past the {plain_bytes} a download without Kavita read',
        )

        r = await c.get('/kosync/users/auth')
        check('login is passed on to Kavita', r.status_code == 200 and answer(r) == {'username': 'reader'})

        push = {'document': h1, 'progress': '3', 'percentage': 0.6, 'device': 'Kobo', 'device_id': 'dev1'}
        r = await c.put('/kosync/syncs/progress', json=push)
        _, told = KOSYNC['calls'][-1]
        check('a push about a download answers as Kavita did', r.status_code == 200, f'status={r.status_code}')
        check("under the download's own hash", answer(r).get('document') == h1, f'{answer(r)}')
        check(
            "while Kavita is told the source's hash and the source page: page 3 after the cover is page 2",
            told.get('document') == source and told.get('progress') == '2',
            f'{told}',
        )
        check(
            'and everything else KOReader sent goes with it',
            {k: told.get(k) for k in ('percentage', 'device', 'device_id')}
            == {'percentage': 0.6, 'device': 'Kobo', 'device_id': 'dev1'},
        )
        r = await c.get(f'/kosync/syncs/progress/{h1}')
        back = answer(r)
        check(
            'pulled again, it comes back as the page pushed, with the percentage of this file',
            r.status_code == 200 and back.get('progress') == '3' and back.get('percentage') == 3 / 5,
            f'{back}',
        )
        check("under the download's own hash, from Kavita as the device", back.get('document') == h1)
        check('and Kavita was asked about the source', KOSYNC['calls'][-1] == ('GET', source))
        back = answer(await c.get(f'/kosync/syncs/progress/{h2}'))
        check(
            'another download of the same book, without the cover, opens on the same source page',
            back.get('progress') == '2' and back.get('percentage') == 2 / 4,
            f'{back}',
        )
        KOSYNC['progress'][source.upper()] = 4
        back = answer(await c.get(f'/kosync/syncs/progress/{h1}'))
        check(
            "a position set elsewhere, in Kavita's own reader, comes back as the first page made from it",
            back.get('progress') == '5' and back.get('percentage') == 1.0,
            f'{back}',
        )
        KOSYNC['progress'].pop(source.upper())
        back = answer(await c.get(f'/kosync/syncs/progress/{h1}'))
        check('no position at all opens on the first page', back.get('progress') == '1', f'{back}')

        stranger = '0123456789abcdef0123456789abcdef'
        r = await c.put('/kosync/syncs/progress', json={**push, 'document': stranger})
        check(
            'a book that did not come through Inksetter is passed on untouched',
            KOSYNC['calls'][-1][1].get('document') == stranger and KOSYNC['calls'][-1][1].get('progress') == '3',
            f'{KOSYNC["calls"][-1]}',
        )
        check("and Kavita's refusal reaches KOReader as it was", r.status_code == 400 and r.text == 'file-missing')
        r = await c.get(f'/kosync/syncs/progress/{stranger}')
        check('a pull about one is passed on too', r.status_code == 400 and KOSYNC['calls'][-1] == ('GET', stranger))

        failing = []
        KOSYNC['failing'] = 503
        try:
            for label, attempt in (
                ('login', lambda: c.get('/kosync/users/auth')),
                ('a push about a download', lambda: c.put('/kosync/syncs/progress', json=push)),
                (
                    'a push about another book',
                    lambda: c.put('/kosync/syncs/progress', json={**push, 'document': stranger}),
                ),
                ('a pull', lambda: c.get(f'/kosync/syncs/progress/{h1}')),
            ):
                try:
                    status = (await attempt()).status_code
                except Exception as exc:
                    status = f'escaped: {type(exc).__name__}'
                failing.append((label, status))
        finally:
            KOSYNC['failing'] = 0
        check(
            "a Kavita failing the sync is Inksetter's 502, not its own 5xx, on every route",
            all(status == 502 for _, status in failing),
            f'{failing}',
        )

        with _catalog(kavita, f'{up}/moved/api/opds/{SEAL_KEY}'):
            r = await c.get('/kosync/users/auth')
            check(
                'a Kavita behind a redirect is followed to it, as a feed is',
                r.status_code == 200 and answer(r) == {'username': 'reader'},
                f'status={r.status_code}',
            )
            calls = len(KOSYNC['calls'])
            r = await c.put('/kosync/syncs/progress', json=push)
            check(
                'and a push reaches it past the redirect, body and all',
                r.status_code == 200
                and len(KOSYNC['calls']) == calls + 1
                and KOSYNC['calls'][-1][1].get('document') == source,
                f'status={r.status_code}',
            )
        with _catalog(kavita, f'{up}/strayed/api/opds/{SEAL_KEY}'):
            r = await c.get('/kosync/users/auth')
        check('a redirect off the upstream host is not followed', r.status_code == 403, f'status={r.status_code}')

        calls = len(KOSYNC['calls'])
        for label, attempt in (
            ('a document that is no hash', c.get('/kosync/syncs/progress/not-a-hash')),
            ('a document with a newline after it', c.get(f'/kosync/syncs/progress/{h1}%0A')),
            (
                'a push whose document ends in a newline',
                c.put('/kosync/syncs/progress', json={**push, 'document': f'{h1}\n'}),
            ),
            ('a push with no document', c.put('/kosync/syncs/progress', json={'progress': '3'})),
            ('a push that is no JSON', c.put('/kosync/syncs/progress', content=b'{not json')),
            ('a push that is a list', c.put('/kosync/syncs/progress', json=[h1])),
        ):
            try:
                status = (await attempt).status_code
            except Exception as exc:
                status = f'escaped: {type(exc).__name__}'
            check(f'{label} is a 400', status == 400, f'status={status}')
        check('and none of them reaches Kavita', len(KOSYNC['calls']) == calls)
        r = await c.put('/kosync/syncs/progress', json={**push, 'progress': '/body/DocFragment[3].0'})
        check(
            'a position that is no page number is passed on as it came',
            KOSYNC['calls'][-1][1].get('progress') == '/body/DocFragment[3].0'
            and KOSYNC['calls'][-1][1].get('document') == h1,
        )

        sliced = 'feedfacefeedfacefeedfacefeedface'
        books.put(sliced, {'source': source, 'pages': [1, 1, 1, 2, 2]})
        await c.put('/kosync/syncs/progress', json={**push, 'document': sliced, 'progress': '2'})
        back = answer(await c.get(f'/kosync/syncs/progress/{sliced}'))
        check(
            'a page in the middle of a slice comes back as itself, not as the first page of the slice',
            KOSYNC['calls'][-2][1].get('progress') == '1' and back.get('progress') == '2',
            f'pushed {KOSYNC["calls"][-2][1].get("progress")}, pulled {back.get("progress")}',
        )
        books.put('../escaped', {'source': source, 'pages': [1]})
        check('a record is never written outside its directory', not (books.root.parent / 'escaped.json').exists())
        fresh = kosync.Books(books.root)
        check('a record outlives the process that wrote it', fresh.get(h1) == books.get(h1) and fresh.get(h1))
        check('a record is only ever looked up by a hash', books.get('../../etc/passwd') is None)

    dead = 'http://127.0.0.1:9/api/opds/' + SEAL_KEY
    with _catalog(kavita, dead), _catalog(opds_upstream, dead):
        r = await c.get(f'/kosync/syncs/progress/{h1}')
    check('Kavita out of reach is a 502', r.status_code == 502, f'status={r.status_code}')
    check('and the answer carries neither its address nor the key', SEAL_KEY not in r.text and ':9/' not in r.text)

    def blocks():
        yield b'a' * 4000
        yield b'b' * 4000

    pending = kosync.Pending(books, source)
    pending.pages.extend([1, 2])
    before = held()
    gen = app_mod._repacking(blocks(), io.BytesIO(), _off_board(), pending)
    await gen.__anext__()
    await gen.aclose()
    check('a download the reader gave up on records nothing', held() == before)
    whole = kosync.Pending(books, source)
    whole.pages.extend([1, 2])
    gen = app_mod._repacking(blocks(), io.BytesIO(), _off_board(), whole)
    async for _ in gen:
        pass
    check(
        'one that finishes is recorded under the hash of every byte it sent',
        books.get(_koreader_md5(b'a' * 4000 + b'b' * 4000)) is not None,
    )

    small = kosync.Books(pathlib.Path(TMP) / 'kosync-prune', kept=2)
    for n in range(4):
        small.put(f'{n:032x}', {'source': source, 'pages': [1]})
        os.utime(small.root / f'{n:032x}.json', (1_000_000 + n, 1_000_000 + n))
    small.prune()
    check(
        'the records are capped, and it is the oldest that go',
        sorted(p.stem for p in small.root.glob('*.json')) == [f'{2:032x}', f'{3:032x}'],
    )

    counted = kosync.Books(pathlib.Path(TMP) / 'kosync-count', kept=10)

    def keep(n: int) -> None:
        counted.put(f'{n:032x}', {'source': source, 'pages': [1]})
        os.utime(counted.root / f'{n:032x}.json', (1_000_000 + n, 1_000_000 + n))

    def stems() -> list[int]:
        return sorted(int(p.stem, 16) for p in counted.root.glob('*.json'))

    for n in range(10):
        keep(n)
    counted.prune()
    (counted.root / f'{10:032x}.json').write_text('{}', encoding='utf-8')
    os.utime(counted.root / f'{10:032x}.json', (1_000_010, 1_000_010))
    counted.prune()
    check(
        'once counted, the records are not scanned again while their count is within the cap',
        stems() == list(range(11)),
        f'{stems()}',
    )
    keep(11)
    counted.prune()
    check(
        'one past the cap prunes the oldest to a tenth below it, so the next downloads need no scan',
        stems() == list(range(3, 12)),
        f'{stems()}',
    )
    keep(12)
    keep(13)
    unlink = pathlib.Path.unlink

    def stuck(path, missing_ok=False):
        if path.stem == f'{3:032x}':
            raise PermissionError('held open')
        return unlink(path, missing_ok=missing_ok)

    with mock.patch.object(pathlib.Path, 'unlink', stuck):
        try:
            counted.prune()
            escaped = ''
        except OSError as exc:
            escaped = type(exc).__name__
    check(
        'a record that cannot be removed, as one held open on Windows, is passed over',
        not escaped and stems() == [3, *range(5, 14)],
        f'{escaped or stems()}',
    )

    rng = np.random.default_rng(5)
    slices = []
    for i in range(36):
        a = np.full((300, 800, 3), 236, np.uint8)
        a[:, 160:] = rng.integers(60, 200, (300, 640, 3), dtype=np.uint8)
        a[:, :160] = (10 + 6 * i, 128, 128)
        if i % 9 == 4:
            a[120:180] = 255
        slices.append(a)
    blob = _archive_of(*slices)
    strip = _strip_profile()
    consumed: dict[int, int] = {}
    origins: dict[int, int] = {}
    tiles = [t for t in webtoon.strip_tiles(_strip_entries(blob), strip, consumed, origins) if t[0] == 'tile']
    told_apart = mismatched = 0
    bands = {10 + 6 * i: i + 1 for i in range(36)}
    for t in tiles:
        shown = {bands.get(int(v)) for row in t[3][:4] for v in row[10:240, 0]}
        if len(shown) != 1 or None in shown:
            continue
        told_apart += 1
        mismatched += shown.pop() != origins.get(t[1])
    check(
        'premise: most webtoon pages open clear of a slice boundary, and the reader runs ahead of them',
        told_apart >= 5 and any(origins[k] != consumed[k] for k in origins),
        f'{told_apart} of {len(tiles)} pages',
    )
    check('a webtoon page is mapped to the slice its first row came from', mismatched == 0, f'{mismatched} wrong')
    sources: list[int] = []
    out = b''.join(cbz.repack_iter(io.BytesIO(blob), strip, 2, sources=sources))
    check(
        'and a repack reports one source page per page written, in order',
        len(sources) == len(_page_names(out)) and sources == sorted(sources) and 1 <= sources[0] <= sources[-1] <= 36,
        f'{sources}',
    )


def check_progress_script() -> None:
    p = profiles.PROFILES['kobo-clara-hd-2e-bw']
    item = web.Item(title='V1', href='/kobo-clara-hd-2e-bw/dl/tok', cover=None, note='', download=True)
    feed = web.Feed(title='S', items=(item,), search=None, up=None, nxt=None, prev=None)
    html = web.page(feed, p, 'http://proxy.test')
    check('a page with downloads carries the script', '<script>' in html)
    check(
        'and points it at the status route for this profile',
        'data-status="http://proxy.test/kobo-clara-hd-2e-bw/dl-status/"' in html,
    )
    check('the plain link survives for a browser without js', 'href="/kobo-clara-hd-2e-bw/dl/tok"' in html)

    shown = list(web.STAGE_LABELS.values())
    check(
        'every stage the badge can show reads as a capitalised word',
        all(s and s[0].isupper() for s in shown),
        f'{[s for s in shown if not (s and s[0].isupper())]}',
    )
    check(
        'the wire stages stay lower case, so the protocol is unchanged',
        all(k.islower() for k in web.STAGE_LABELS),
        f'{[k for k in web.STAGE_LABELS if not k.islower()]}',
    )
    missing = [s for s in shown if f'"{s}"' not in html]
    check('the script is handed every label', not missing, f'{missing}')
    body = html.split('<script>')[1].split('</script>')[0]
    skeleton = body.replace(json.dumps(web.STAGE_LABELS).replace('<', '\\u003c'), '')
    spoken = {s.lower() for s in shown}
    hardcoded = [q for q in re.findall(r"'([^']*)'", skeleton) if q.lower() in spoken]
    check(
        'and speaks no stage of its own, in any case',
        not hardcoded,
        f'{hardcoded}',
    )
    check(
        'and every stage the server reports has a label',
        {'starting', 'fetching', 'repacking', 'done', 'error'} <= set(web.STAGE_LABELS),
    )

    nav = web.Item(title='S', href='/kobo-clara-hd-2e-bw/b/tok', cover=None, note='', download=False)
    grid = web.page(
        web.Feed(title='S', items=(nav,), search=None, up=None, nxt=None, prev=None), p, 'http://proxy.test'
    )
    check('a page with nothing to download carries no script', '<script>' not in grid)
    check('and no status hook either', 'data-status' not in grid)


def _crumbs(html: str) -> tuple[list[tuple[str, str]], str]:
    nav = re.search(r'<nav class="crumbs">(.*?)</nav>', html, re.S)
    inner = nav.group(1) if nav else ''
    here = re.search(r'<b>([^<]*)</b>', inner)
    return re.findall(r'<a href="([^"]*)">([^<]*)</a>', inner), (here.group(1) if here else '')


async def check_trail(c) -> None:
    up = 'http://127.0.0.1:8899'
    nav = encode_token(f'{up}/opds/v1.2/nav')

    top = (await c.get(f'/kobo-clara-hd-2e-bw/b/{nav}')).text
    links, here = _crumbs(top)
    check(
        'with no trail yet, only the feed\'s own rel="up" stands in',
        here == 'Shelves' and [t for _, t in links] == ['Profiles', 'Up'],
        f'{[t for _, t in links]}',
    )

    step = re.search(r'<a class="t" href="([^"]+)"', top).group(1).replace('&amp;', '&')
    check('a navigation link carries a trail', f'{web.TRAIL_PARAM}=' in step, step[-40:])

    mid = (await c.get(step.replace('http://proxy.test', ''))).text
    links, here = _crumbs(mid)
    titles = [t for _, t in links]
    check(
        'one level down, the parent becomes a crumb', here == 'Manga' and titles == ['Profiles', 'Shelves'], f'{titles}'
    )
    check(
        'and that crumb points back at the parent',
        len(links) > 1 and f'/kobo-clara-hd-2e-bw/b/{nav}' in links[1][0],
        links[1][0] if len(links) > 1 else 'no crumb',
    )

    step2 = re.search(r'<a class="t" href="([^"]+)"', mid).group(1).replace('&amp;', '&')
    deep = (await c.get(step2.replace('http://proxy.test', ''))).text
    links, here = _crumbs(deep)
    check(
        'two levels down, the whole walk is on show',
        here == 'Fake' and [t for _, t in links] == ['Profiles', 'Shelves', 'Manga'],
        f'{[t for _, t in links]}',
    )
    deep_links = links + [('', '')] * 3
    check(
        'the first crumb drops the trail it no longer needs',
        f'{web.TRAIL_PARAM}=' not in deep_links[1][0],
        deep_links[1][0],
    )
    own = web.decode_trail(deep_links[2][0].partition(f'{web.TRAIL_PARAM}=')[2])
    check(
        'while the second keeps just its own ancestors',
        len(own) == 1 and own[0][1] == 'Shelves',
        f'{[t for _, t in own]}',
    )

    back = (await c.get(deep_links[1][0].replace('http://proxy.test', '') or '/')).text
    _, here = _crumbs(back)
    check('clicking a crumb lands back on that page', here == 'Shelves')

    check('a download link is not burdened with a trail', f'?{web.TRAIL_PARAM}=' not in _dl_href(deep))
    nxt = re.search(r'<a href="([^"]*)">Next', top)
    check(
        "next keeps the page's own trail, not its children's",
        nxt is not None and f'{web.TRAIL_PARAM}=' not in nxt.group(1),
        nxt.group(1) if nxt else 'no next',
    )

    junk = await c.get(f'/kobo-clara-hd-2e-bw/b/{nav}', params={web.TRAIL_PARAM: 'not~valid~base64!!'})
    check(
        'a corrupt trail is dropped, not fatal',
        junk.status_code == 200 and _crumbs(junk.text)[1] == 'Shelves',
        f'status={junk.status_code}',
    )
    check('and is never echoed back into a link', 'not~valid~base64' not in junk.text)

    hostile = web.encode_trail([('javascript:alert(1)', 'Evil'), ('../../etc', 'Worse')])
    r = await c.get(f'/kobo-clara-hd-2e-bw/b/{nav}', params={web.TRAIL_PARAM: hostile})
    check(
        'a trail cannot smuggle a link of its own onto the page',
        'javascript:' not in r.text and '../../etc' not in r.text,
    )

    pairs12 = [(encode_token(f'{up}/opds/v1.2/n{i}'), f'L{i}') for i in range(12)]
    raw12 = '\n'.join(f'{tok}\t{title}' for tok, title in pairs12)
    forged = base64.urlsafe_b64encode(raw12.encode()).decode().rstrip('=')
    links, _ = _crumbs((await c.get(f'/kobo-clara-hd-2e-bw/b/{nav}', params={web.TRAIL_PARAM: forged})).text)
    check(
        'a trail cannot grow without bound, even one written by hand past the cap',
        len(links) == web.TRAIL_MAX + 1,
        f'{len(links) - 1} crumbs from 12 entries, cap {web.TRAIL_MAX}',
    )
    long_trail = web.encode_trail(pairs12)
    written = base64.urlsafe_b64decode(long_trail + '=' * (-len(long_trail) % 4)).decode()
    check(
        'and it is capped where it is written, not only where it is read',
        written.count('\n') + 1 == web.TRAIL_MAX,
        f'{written.count(chr(10)) + 1} entries written',
    )

    form = re.search(r'<form class="q".*?</form>', deep, re.S).group(0)
    check('the search form carries the trail forward too', f'name="{web.TRAIL_PARAM}"' in form)


def _dl_href(html: str) -> str:
    found = re.search(r'<a class="dl" href="([^"]*)"', html)
    return found.group(1) if found else ''


_KF8_DIGITS = '0123456789ABCDEFGHIJKLMNOPQRSTUV'


def _kf8_u32(b: bytes, at: int) -> int:
    return struct.unpack_from('>I', b, at)[0]


def _kf8_fvwi(b: bytes, pos: int) -> tuple[int, int]:
    n = 0
    while True:
        c = b[pos]
        pos += 1
        n = n << 7 | c & 0x7F
        if c & 0x80:
            return n, pos


def _kf8_strip(rec: bytes, flags: int) -> tuple[bytes, list[bytes]]:
    entries = []
    for bit in range(1, 16):
        if flags >> bit & 1:
            size = shift = k = 0
            while True:
                k += 1
                c = rec[-k]
                size |= (c & 0x7F) << shift
                shift += 7
                if c & 0x80:
                    break
            entries.append(rec[len(rec) - size : len(rec) - k])
            rec = rec[: len(rec) - size]
    if flags & 1:
        rec = rec[: len(rec) - ((rec[-1] & 3) + 1)]
    return rec, entries


def _kf8_index(recs: list[bytes], at: int) -> tuple[list[tuple[str, dict]], list[bytes], list[bytes]]:
    head = recs[at]
    count, cncx = _kf8_u32(head, 24), _kf8_u32(head, 52)
    tagx = _kf8_u32(head, 180)
    tags = [tuple(head[k : k + 4]) for k in range(tagx + 12, tagx + _kf8_u32(head, tagx + 4), 4)]
    entries = []
    data = recs[at + 1 : at + 1 + count]
    for rec in data:
        idxt = _kf8_u32(rec, 20)
        for k in range(_kf8_u32(rec, 24)):
            pos = struct.unpack_from('>H', rec, idxt + 4 + 2 * k)[0]
            key = rec[pos + 1 : pos + 1 + rec[pos]].decode()
            pos += 1 + rec[pos]
            control = rec[pos]
            pos += 1
            values: dict[int, list[int]] = {}
            for tag, per, mask, end in tags:
                if end:
                    break
                low = mask & -mask
                for _ in range((control & mask) // low * per):
                    value, pos = _kf8_fvwi(rec, pos)
                    values.setdefault(tag, []).append(value)
            entries.append((key, values))
    return entries, recs[at + 1 + count : at + 1 + count + cncx], [head, *data]


def _kf8_string(cncx: list[bytes], offset: int) -> str:
    rec = cncx[offset >> 16]
    length, pos = _kf8_fvwi(rec, offset & 0xFFFF)
    return rec[pos : pos + length].decode()


def _kf8_read(data: bytes) -> dict:
    count = struct.unpack_from('>H', data, 76)[0]
    offs = [_kf8_u32(data, 78 + 8 * i) for i in range(count)] + [len(data)]
    recs = [data[offs[i] : offs[i + 1]] for i in range(count)]
    r0 = recs[0]
    compression, _, text_length, ntext, record_size = struct.unpack_from('>HHIHH', r0, 0)
    exth_at = 16 + _kf8_u32(r0, 20)
    exth, exth_all, pos = {}, [], exth_at + 12
    for _ in range(_kf8_u32(r0, exth_at + 8)):
        code, size = struct.unpack_from('>II', r0, pos)
        exth[code] = r0[pos + 8 : pos + size]
        exth_all.append((code, exth[code]))
        pos += size
    flags = _kf8_u32(r0, 240)
    split = [_kf8_strip(r, flags) for r in recs[1 : 1 + ntext]]
    text = b''.join(t for t, _ in split)
    fdst = recs[_kf8_u32(r0, 192)]
    flows = [struct.unpack_from('>II', fdst, 12 + 8 * k) for k in range(_kf8_u32(fdst, 8))]
    skel, _, skel_records = _kf8_index(recs, _kf8_u32(r0, 252))
    chunks, chunk_cncx, chunk_records = _kf8_index(recs, _kf8_u32(r0, 248))
    toc, toc_cncx, toc_records = _kf8_index(recs, _kf8_u32(r0, 244))
    first_image = _kf8_u32(r0, 108)

    pieces: dict[int, list] = {}
    for key, v in chunks:
        pieces.setdefault(v[3][0], []).append((int(key), v[6][0], v[6][1], _kf8_string(chunk_cncx, v[2][0])))
    pages = []
    for number, (_, v) in enumerate(skel):
        start, length = v[6][0], v[6][1]
        html = text[start : start + length]
        after = start + length
        selectors = []
        for insert, at, size, selector in reversed(pieces.get(number, [])):
            cut = insert - start
            html = html[:cut] + text[after + at : after + at + size] + html[cut:]
            selectors.append(selector)
        html = html.decode()
        images = []
        for digits, mime in re.findall(r'kindle:embed:([0-9A-V]{4})\?mime=([\w/]+)', html):
            index = 0
            for ch in digits:
                index = index * 32 + _KF8_DIGITS.index(ch)
            images.append((recs[first_image + index - 1], mime))
        viewport = re.search(r'name="viewport" content="width=(\d+), height=(\d+)"', html)
        body_aid = re.search(r'<body[^>]* aid="([^"]+)"', html)
        pages.append(
            {
                'html': html,
                'images': images,
                'viewport': (int(viewport.group(1)), int(viewport.group(2))) if viewport else None,
                'selectors': selectors,
                'body_aid': body_aid.group(1) if body_aid else None,
            }
        )
    return {
        'type': data[60:68],
        'name': data[:32],
        'compression': compression,
        'text_length': text_length,
        'record_size': record_size,
        'text': text,
        'text_records': [t for t, _ in split],
        'trailing': [e for _, e in split],
        'flows': flows,
        'exth': exth,
        'authors': [v.decode() for c, v in exth_all if c == 100],
        'pages': pages,
        'toc': [(v[1][0], v[2][0], _kf8_string(toc_cncx, v[3][0]), v[6]) for _, v in toc],
        'index_records': skel_records + chunk_records + toc_records,
        'images': recs[first_image : _kf8_u32(r0, 192)],
        'skel_records': len(skel_records) - 1,
        'chunk_cncx': len(chunk_cncx),
        'records': recs,
    }


def _kf8_tbs_ok(book: dict) -> list[int]:
    wrong = []
    start = 0
    for k, (text, entries) in enumerate(zip(book['text_records'], book['trailing'], strict=True)):
        end = start + len(text)
        touching = [i for i, (at, length, _, _) in enumerate(book['toc']) if at < end and at + length > start]
        seq = entries[0] if entries else b''
        if not touching:
            ok = seq == b''
        elif not seq:
            ok = False
        else:
            value, pos = _kf8_fvwi(seq, 0)
            first, flags = value >> 3, value & 7
            count = 1
            if flags & 2:
                _, pos = _kf8_fvwi(seq, pos)
            if flags & 4:
                count = seq[pos]
            ok = first == touching[0] and count == len(touching)
        if not ok:
            wrong.append(k)
        start = end
    return wrong


def _tiny_png(n: int) -> bytes:
    raw = b'\0' + bytes((n >> 8 & 255, n & 255, 7))
    return (
        b'\x89PNG\r\n\x1a\n'
        + _png_chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0))
        + _png_chunk(b'IDAT', zlib.compress(raw))
        + _png_chunk(b'IEND', b'')
    )


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))


def check_azw3_book() -> None:
    from inksetter.imaging import azw3

    kp = profiles.PROFILES['kindle-colorsoft-1-2']
    w, h = kp.width, kp.height
    grey, _ = pipeline.render_page(fake_page(1), kp)
    colour, _ = pipeline.render_page(fake_colour_page(), kp)
    photo = pyvips.Image.new_from_memory(np.full((h, w, 3), 90, np.uint8).tobytes(), w, h, 3, 'uchar')
    jpeg = photo.jpegsave_buffer(Q=90)
    wide = np.zeros((600, 800, 3), np.uint8)
    wide[:, :, 0] = np.arange(800) % 256
    webp = pyvips.Image.new_from_memory(wide.tobytes(), 800, 600, 3, 'uchar').webpsave_buffer(lossless=True)
    check('premise: the grey page is a 4-bit PNG', grey[24:26] == b'\x04\x00', grey[24:26].hex())
    check('premise: the colour page is a palette PNG', colour[24:26] == b'\x08\x03', colour[24:26].hex())

    title = 'Fake Vol 1 — ünïcode'
    book = azw3.Book(io.BytesIO(), w, h, title, 'ident-a')
    for name, blob in (('1.png', grey), ('2.png', colour), ('3.jpg', jpeg), ('4.webp', webp), ('5.png', b'junk')):
        book.page(name, blob)
    data = b''.join(book.finish())
    got = _kf8_read(data)

    check('an AZW3 is a BOOKMOBI PalmDB', got['type'] == b'BOOKMOBI', repr(got['type']))
    check(
        'its database name is plain ASCII, as a PalmDB name has to be',
        all(32 < c < 127 for c in got['name'].rstrip(b'\0')) and got['name'][31] == 0,
        repr(got['name']),
    )
    check(
        'the text is uncompressed and every record holds 4096 bytes of it but the last',
        got['compression'] == 1
        and got['record_size'] == 4096
        and all(len(t) == 4096 for t in got['text_records'][:-1])
        and 0 < len(got['text_records'][-1]) <= 4096,
        f'compression {got["compression"]}, {[len(t) for t in got["text_records"]]}',
    )
    check('record 0 gives the text length', got['text_length'] == len(got['text']), f'{got["text_length"]}')
    check(
        'the flows are the pages and then their stylesheet',
        got['flows'][0][0] == 0 and got['flows'][0][1] == got['flows'][1][0] and got['flows'][1][1] == len(got['text']),
        f'{got["flows"]}',
    )
    exth = got['exth']
    for code, want, label in (
        (122, b'true', 'fixed layout'),
        (123, b'comic', 'a comic'),
        (126, f'{w}x{h}'.encode(), 'at the panel resolution'),
        (501, b'PDOC', 'filed as a personal document, the one sideloaded kind whose cover the library shows'),
        (503, title.encode('utf-8'), 'titled'),
        (125, struct.pack('>I', 5), 'with a resource per page and one for the thumbnail'),
        (201, struct.pack('>I', 0), 'with its first page for a cover'),
        (129, b'kindle:embed:0001', 'with the cover named as KF8 names a picture'),
    ):
        check(f'the book says it is {label}', exth.get(code) == want, f'{code}: {exth.get(code)!r}')
    thumb_at = _kf8_u32(exth[202], 0) if len(exth.get(202, b'')) == 4 else None
    thumb = got['images'][thumb_at] if thumb_at is not None and thumb_at < len(got['images']) else b''
    small = pyvips.Image.new_from_buffer(grey, '').thumbnail_image(900, height=1350)
    seen = pyvips.Image.new_from_buffer(thumb, '') if thumb.startswith(b'\xff\xd8\xff\xe0') else None
    check(
        'with no picture behind it, the thumbnail is a JFIF JPEG of the first page itself, within 900 by 1350',
        seen is not None
        and (seen.width, seen.height) == (small.width, small.height)
        and (seen.colourspace('b-w') - small.colourspace('b-w')).abs().avg() < 4,
        f'{thumb[:4]!r} {(seen.width, seen.height) if seen else None}',
    )
    check(
        'and it sits right after the cover, where calibre puts it, and is no page',
        thumb_at == 1 and all(img != thumb for p in got['pages'] for img, _ in p['images']),
        f'at {thumb_at}',
    )

    pages = got['pages']
    check('a page the Kindle cannot show is left out, and only that', len(pages) == 4, f'{len(pages)} pages')
    shown = [p['images'][0] for p in pages if len(p['images']) == 1]
    check(
        'every other page is its own picture, as handed in and in order',
        [img for img, _ in shown[:3]] == [grey, colour, jpeg],
        f'{len(shown)} pages with one image',
    )
    check(
        'and each is labelled with its type',
        [mime for _, mime in shown] == ['image/png', 'image/png', 'image/jpeg', 'image/png'],
        f'{[mime for _, mime in shown]}',
    )
    converted = shown[3][0] if len(shown) == 4 else b''
    same = converted.startswith(b'\x89PNG') and np.array_equal(
        pyvips.Image.new_from_buffer(converted, '').numpy()[..., :3], wide
    )
    check('a WebP page, which KF8 has no place for, goes in as a PNG of the same pixels', same)
    check(
        'every page is laid out at the panel size',
        all(p['viewport'] == (w, h) for p in pages),
        f'{[p["viewport"] for p in pages]}',
    )
    check(
        'every fragment goes into the body of its own page',
        all(p['selectors'] == [f"P-//*[@aid='{p['body_aid']}']"] for p in pages),
        f'{[(p["selectors"], p["body_aid"]) for p in pages][:2]}',
    )
    scale = min(w / 800, h / 600)
    fw, fh = round(800 * scale), round(600 * scale)
    css = got['text'][got['flows'][1][0] :].decode()
    cls = re.search(r'class="(\w+)"/></div>', pages[3]['html']) if len(pages) == 4 else None
    rule = re.search(r'\.' + cls.group(1) + r' \{([^}]*)\}', css) if cls else None
    check(
        'a page off the panel shape is fitted to it and centred',
        rule is not None
        and f'width: {fw}px' in rule.group(1)
        and f'height: {fh}px' in rule.group(1)
        and f'margin: {(h - fh) // 2}px 0 0 {(w - fw) // 2}px' in rule.group(1),
        ' '.join(rule.group(1).split()) if rule else 'no rule',
    )
    check(
        'a panel-sized page is shown at exactly its own size',
        all(
            re.search(
                r'\.' + re.search(r'class="(\w+)"/></div>', p['html']).group(1) + rf' \{{[^}}]*height: {h}px;[^}}]*'
                rf'width: {w}px;[^}}]*margin: 0;',
                css,
            )
            for p in pages[:3]
        ),
    )
    check(
        'the contents name every page, from its body tag',
        [label for _, _, label, _ in got['toc']] == [f'Page {i}' for i in range(1, 5)]
        and all(got['text'][at : at + 5] == b'<body' for at, _, _, _ in got['toc']),
        f'{got["toc"][:2]}',
    )
    bad = _kf8_tbs_ok(got)
    check('every text record names the contents entries that touch it', not bad, f'records {bad[:5]}')

    def thumbnail_of(source) -> pyvips.Image | None:
        made = azw3.Book(io.BytesIO(), w, h, 'x', 'x')
        made.page('1.png', grey, source)
        book = _kf8_read(b''.join(made.finish()))
        at = book['exth'].get(202)
        blob = book['images'][_kf8_u32(at, 0)] if at else b''
        return pyvips.Image.new_from_buffer(blob, '') if blob.startswith(b'\xff\xd8\xff\xe0') else None

    def fitted(sw: int, sh: int) -> tuple[int, int]:
        scale = min(1.0, 900 / sw, 1350 / sh)
        return round(sw * scale), round(sh * scale)

    def near(a: pyvips.Image | None, wh: tuple[int, int]) -> bool:
        return a is not None and abs(a.width - wh[0]) <= 1 and abs(a.height - wh[1]) <= 1

    def like(a: pyvips.Image, source: bytes) -> float:
        b = pyvips.Image.new_from_buffer(source, '').thumbnail_image(a.width, height=a.height, size='force')
        b = b.flatten(background=255) if b.hasalpha() else b
        return (a.colourspace('b-w') - b.colourspace('b-w')).abs().avg()

    narrow = fake_colour_page(1300, 2000)
    seen = thumbnail_of(narrow)
    check(
        'a page that came from a picture gets its thumbnail from that picture, at its own shape, not the panel',
        near(seen, fitted(1300, 2000)) and like(seen, narrow) < 6,
        f'{(seen.width, seen.height) if seen else None} for a 1300 by 2000 picture',
    )
    small_source = fake_colour_page(400, 600)
    seen = thumbnail_of(small_source)
    check(
        'a picture smaller than the box is not enlarged for it',
        near(seen, (400, 600)),
        f'{(seen.width, seen.height) if seen else None}',
    )
    clear = np.zeros((1500, 1000, 4), np.uint8)
    clear[300:1200, 200:800] = (200, 40, 40, 255)
    holed = pyvips.Image.new_from_array(clear).copy(interpretation='srgb').pngsave_buffer()
    seen = thumbnail_of(holed)
    corner = seen.crop(0, 0, 20, 20).avg() if seen else 0
    check(
        'a transparent picture is laid on white, as a page would be',
        near(seen, fitted(1000, 1500)) and corner > 240,
        f'{(seen.width, seen.height) if seen else None}, corner {corner:.0f}',
    )
    lying = pyvips.Image.new_from_buffer(narrow, '').rot90().copy()
    lying.set_type(pyvips.GValue.gint_type, 'orientation', 8)
    seen = thumbnail_of(lying.jpegsave_buffer(Q=92))
    check(
        'a picture stored on its side, as a camera stores one, is turned the way its EXIF says',
        near(seen, fitted(1300, 2000)) and like(seen, narrow) < 8,
        f'{(seen.width, seen.height) if seen else None}',
    )
    seen = thumbnail_of(b'not a picture')
    check(
        'and a picture that will not open leaves the page to stand for itself',
        near(seen, fitted(w, h)),
        f'{(seen.width, seen.height) if seen else None}',
    )

    again = azw3.Book(io.BytesIO(), w, h, title, 'ident-a')
    again.page('1.png', grey)
    other = azw3.Book(io.BytesIO(), w, h, title, 'ident-b')
    other.page('1.png', grey)
    first = _kf8_read(b''.join(again.finish()))['exth'][113]
    second = _kf8_read(b''.join(other.finish()))['exth'][113]
    check(
        'a book keeps its ASIN when made again, and another book gets another',
        first == exth[113] != second and b'ident' not in first,
        f'{first!r} {second!r}',
    )

    empty = azw3.Book(io.BytesIO(), w, h, 'x', 'x')
    try:
        b''.join(empty.finish())
        refused = False
    except ValueError:
        refused = True
    check('a book with no page in it is refused, not written', refused)

    def described(info: bytes | None, meta: bytes | None = None, name: str = 'ComicInfo.xml') -> dict:
        made = azw3.Book(io.BytesIO(), w, h, 'x', 'x')
        if info is not None:
            made.copy(name, info)
        made.page('1.png', grey)
        return _kf8_read(b''.join(made.finish(meta)))

    def comicinfo(**fields: str) -> bytes:
        return ('<ComicInfo>' + ''.join(f'<{k}>{v}</{k}>' for k, v in fields.items()) + '</ComicInfo>').encode()

    def direction(book: dict) -> tuple:
        return book['exth'].get(527), book['exth'].get(525)

    got = described(MANGA_INFO.encode())
    check(
        "a book takes its authors from its ComicInfo's Writer, one record each, and its Penciller only failing that",
        got['authors'] == ['BlueBrand', 'Fujimaru'],
        f'{got["authors"]}',
    )
    check(
        'and turns right to left where its ComicInfo calls it right-to-left manga, as calibre marks a book so',
        direction(got) == (b'rtl', b'horizontal-rl'),
        f'{direction(got)}',
    )
    for value, rtl in (('Yes', True), ('yes', True), ('No', False), ('Unknown', False)):
        got = described(comicinfo(Manga=value))
        check(
            f'Manga={value} turns it {"right to left" if rtl else "left to right"}',
            direction(got) == ((b'rtl', b'horizontal-rl') if rtl else (b'ltr', b'horizontal-lr')),
            f'{direction(got)}',
        )
    got = described(None)
    check(
        'a book with no ComicInfo has no author and turns left to right',
        got['authors'] == [] and direction(got) == (b'ltr', b'horizontal-lr'),
        f'{got["authors"]} {direction(got)}',
    )
    got = described(comicinfo(Penciller='Artist One'))
    check('a ComicInfo with no Writer gives its Penciller', got['authors'] == ['Artist One'], f'{got["authors"]}')
    got = described(comicinfo(Writer=' A ,  A, B  C ,, '))
    check('names are trimmed, spaced once and taken once', got['authors'] == ['A', 'B C'], f'{got["authors"]}')
    got = described(None, meta=comicinfo(Writer='From Kavita', Manga='Yes'))
    check(
        'where the archive has no ComicInfo, the generated one is read',
        got['authors'] == ['From Kavita'] and direction(got)[0] == b'rtl',
        f'{got["authors"]} {direction(got)}',
    )
    got = described(comicinfo(Writer='Its Own'), meta=comicinfo(Writer='From Kavita'))
    check("and where it has one, the archive's own wins", got['authors'] == ['Its Own'], f'{got["authors"]}')
    got = described(comicinfo(Writer='In A Folder'), name='Meta/comicinfo.XML')
    check('a ComicInfo in a folder, in any case, is read', got['authors'] == ['In A Folder'], f'{got["authors"]}')
    got = described(b'<ComicInfo xmlns="urn:x"><Writer>Spaced Name</Writer></ComicInfo>')
    check('a ComicInfo with a namespace of its own is read', got['authors'] == ['Spaced Name'], f'{got["authors"]}')
    for label, broken in (('cut short', b'<ComicInfo><Writer>Half'), ('no XML at all', b'\xff\xfe\x00junk')):
        try:
            got = described(broken)
            fine = got['authors'] == [] and direction(got)[0] == b'ltr'
        except Exception as exc:
            fine = False
            got = {'authors': repr(exc)}
        check(f'a ComicInfo {label} is passed over, not fatal', fine, f'{got["authors"]}')

    archive = io.BytesIO()
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('p000.jpg', fake_page(0))
        z.writestr('extra/preview.dat', grey)
        z.writestr('p001.jpg', fake_page(1))
    shelf = azw3.Book(io.BytesIO(), w, h, 'x', 'x')
    repacked = _kf8_read(b''.join(cbz.repack_iter(io.BytesIO(archive.getvalue()), kp, 2, out=shelf)))
    check(
        'a repack hands the book its pages only: a file that is no page stays out, picture or not',
        len(repacked['pages']) == 2,
        f'{len(repacked["pages"])} pages',
    )

    many = 4600
    big = azw3.Book(io.BytesIO(), w, h, 'Long', 'long')
    for n in range(many):
        big.page(f'{n}.png', _tiny_png(n))
    got = _kf8_read(b''.join(big.finish()))
    order = [p['images'][0][0] if p['images'] else b'' for p in got['pages']]
    check(
        'a long book keeps every page, each on its own picture',
        len(order) == many and order == [_tiny_png(n) for n in range(many)],
        f'{len(order)} pages',
    )
    check(
        'premise: the long book needs more than one record for an index and its strings',
        got['skel_records'] > 1 and got['chunk_cncx'] > 1,
        f'{got["skel_records"]} skeleton records, {got["chunk_cncx"]} string records',
    )
    sizes = [len(r) for r in got['index_records']]
    check('no index record reaches 64 KiB, which its offsets cannot address', max(sizes) < 0x10000, f'{max(sizes)}')
    bad = _kf8_tbs_ok(got)
    check(
        'and every text record of it still names the contents entries that touch it',
        not bad,
        f'{len(bad)} of {len(got["text_records"])} wrong',
    )
    check(
        'its contents key every page in order',
        [label for _, _, label, _ in got['toc']] == [f'Page {i}' for i in range(1, many + 1)],
    )


async def check_azw3_download(c) -> None:
    feed = (await c.get('/kindle-colorsoft-1-2/catalog')).text
    tok = re.search(r'/kindle-colorsoft-1-2/dl/([\w-]+)', feed).group(1)
    check('a reader is never offered the Kindle book in a feed', '/azw3/' not in feed)

    r = await _get(c, f'/kindle-colorsoft-1-2/azw3/{tok}.azw3')
    check(
        'a Kindle profile makes an AZW3',
        r.status_code == 200 and r.headers.get('content-type') == 'application/x-mobi8-ebook',
        f'{r.status_code} {r.headers.get("content-type")}',
    )
    check(
        'named after the upstream file',
        r.headers.get('content-disposition') == 'attachment; filename="Fake Vol 1.azw3"',
        repr(r.headers.get('content-disposition')),
    )
    for segment, title in (
        ('Fake%20Vol%201.cbz', 'Fake Vol 1'),
        ('Fake%20Vol%201.ZIP', 'Fake Vol 1'),
        ('Vol.%2012', 'Vol. 12'),
        ('One%20Piece%20v1.5', 'One Piece v1.5'),
        ('.cbz', '.cbz'),
    ):
        got = app_mod._kindle_name(f'http://127.0.0.1:8899/opds/v1.2/{segment}', {})
        check(
            f'a download named {segment} makes a book titled {title!r}, losing only an archive suffix',
            got == (title, f'{title}.azw3'),
            f'{got}',
        )
    try:
        book = _kf8_read(r.content)
    except Exception as exc:
        book = {'pages': [], 'exth': {}}
        check('the AZW3 reads back', False, f'{type(exc).__name__}: {exc}')
    packed = await c.get(f'/kindle-colorsoft-1-2/dl/{tok}')
    zf = zipfile.ZipFile(io.BytesIO(packed.content))
    pages = [zf.read(n) for n in sorted(zf.namelist()) if n.endswith(_PAGE_SUFFIXES)]
    got = [p['images'][0][0] for p in book['pages'] if p['images']]
    check('premise: the CBZ has every page', len(pages) >= 3, f'{len(pages)}')
    check(
        'its pages are the CBZ pages of the same profile, in order',
        got == pages,
        f'{len(got)} pages against {len(pages)}',
    )
    check('its title is the upstream file name', book['exth'].get(503) == b'Fake Vol 1', repr(book['exth'].get(503)))

    def library_cover(got) -> pyvips.Image | None:
        at = got['exth'].get(202)
        blob = got['images'][_kf8_u32(at, 0)] if at else b''
        return pyvips.Image.new_from_buffer(blob, '') if blob.startswith(b'\xff\xd8\xff') else None

    def resembles(seen: pyvips.Image, source: bytes) -> float:
        want = pyvips.Image.new_from_buffer(source, '').thumbnail_image(seen.width, height=seen.height, size='force')
        return (seen.colourspace('b-w') - want.colourspace('b-w')).abs().avg()

    seen = library_cover(book)
    check(
        "the library cover is page 1's own picture at its own shape, 2:3, not the panel's padded 3:4",
        seen is not None and (seen.width, seen.height) == (900, 1350) and resembles(seen, fake_page(0)) < 6,
        f'{(seen.width, seen.height) if seen else None}',
    )
    up = 'http://127.0.0.1:8899/opds/v1.2'
    covered = encode_token(f'{up}/books/7/file', f'{up}/narrow-cover')
    r = await _get(c, f'/kindle-colorsoft-1-2/azw3/{covered}.azw3')
    got = _kf8_read(r.content) if r.status_code == 200 else {'pages': [], 'exth': {}, 'images': []}
    packed = zipfile.ZipFile(io.BytesIO((await c.get(f'/kindle-colorsoft-1-2/dl/{covered}')).content))
    cbz_pages = [packed.read(n) for n in sorted(packed.namelist()) if n.endswith(_PAGE_SUFFIXES)]
    check(
        'premise: a server cover unlike page 1 is put in front of it',
        len(cbz_pages) == len(pages) + 1 and [p['images'][0][0] for p in got['pages'] if p['images']] == cbz_pages,
        f'{len(cbz_pages)} pages against {len(pages)}',
    )
    seen = library_cover(got)
    check(
        'and the library cover is that cover as the server sent it, at its own narrow shape',
        seen is not None and (seen.width, seen.height) == (844, 1350) and resembles(seen, NARROW_COVER) < 6,
        f'{(seen.width, seen.height) if seen else None}',
    )

    from inksetter import kavita

    async def as_book(path: str) -> dict:
        r = await _get(c, f'/kindle-colorsoft-1-2/azw3/{encode_token(f"{up}/{path}")}.azw3')
        return _kf8_read(r.content) if r.status_code == 200 else {'authors': None, 'exth': {}}

    got = await as_book('manga.cbz')
    check(
        "a download takes its authors and reading direction from the archive's ComicInfo",
        got['authors'] == ['BlueBrand', 'Fujimaru'] and got['exth'].get(527) == b'rtl',
        f'{got["authors"]} {got["exth"].get(527)}',
    )
    got = await as_book('bare.cbz')
    check(
        'premise: an archive with no ComicInfo, and no Kavita to ask, has no author and turns left to right',
        got['authors'] == [] and got['exth'].get(527) == b'ltr',
        f'{got["authors"]} {got["exth"].get(527)}',
    )
    series = {
        'series': {'name': 'Example Manga', 'format': 1},
        'manga': True,
        'meta': {'writers': [{'name': 'Kavita Writer'}], 'pencillers': [{'name': 'Kavita Artist'}]},
        'numbers': {},
    }

    async def from_kavita(url: str):  # noqa: ARG001
        return lambda sizes: kavita.render(series, '1', sizes)

    with mock.patch.object(app_mod.kavita, 'for_download', from_kavita):
        got = await as_book('bare.cbz')
    check(
        "with Kavita's generated ComicInfo it takes Kavita's writer, and a manga series turns right to left",
        got['authors'] == ['Kavita Writer'] and got['exth'].get(527) == b'rtl',
        f'{got["authors"]} {got["exth"].get(527)}',
    )

    snap = (await c.get('/status')).json()
    mine = [d for d in snap['downloads'] if d['name'] == 'Fake Vol 1.azw3']
    check(
        'the status page shows it under its own name, finished, every byte counted',
        bool(mine) and mine[0]['stage'] == 'done' and mine[0]['sent'] == len(r.content),
        f'{mine[:1]}',
    )

    h = await c.request('HEAD', f'/kindle-colorsoft-1-2/azw3/{tok}.azw3')
    check(
        'HEAD answers the type, with no body and no length',
        h.status_code == 200
        and h.headers.get('content-type') == 'application/x-mobi8-ebook'
        and not h.content
        and 'content-length' not in {k.lower() for k in h.headers},
        f'{h.status_code} {dict(h.headers)}',
    )
    check(
        'and the name the GET gives the book',
        h.headers.get('content-disposition') == 'attachment; filename="Fake Vol 1.azw3"',
        repr(h.headers.get('content-disposition')),
    )
    h = await _send(c, 'HEAD', f'/kindle-colorsoft-1-2/azw3/{encode_token(f"{up}/missing")}.azw3')
    check('HEAD on a file the upstream does not have is its 404, as the GET is', h.status_code == 404, h.text)

    for prof in ('kobo-clara-hd-2e-bw', 'kobo-libra-colour', 'passthrough'):
        r = await _get(c, f'/{prof}/azw3/{tok}.azw3')
        check(f'{prof} makes no AZW3', r.status_code == 404, f'status={r.status_code}')
    r = await _get(c, '/kindle-colorsoft-1-2/azw3/!!!not-a-token.azw3')
    check('a malformed token is 400 here too', r.status_code == 400, f'status={r.status_code}')

    for prof in ('kindle-colorsoft-1-2-webtoon', 'kindle-scribe-colorsoft-webtoon'):
        r = await _get(c, f'/{prof}/azw3/{tok}.azw3')
        check(
            f'{prof} makes no AZW3, since a webtoon volume runs past the 2 GiB a Kindle reads',
            r.status_code == 404,
            f'status={r.status_code}',
        )
    from inksetter.imaging import azw3

    paged = profiles.PROFILES['kindle-colorsoft-1-2']
    as_webp = azw3.profile_for(dataclasses.replace(paged, fmt='webpc'))
    check(
        'a Kindle profile that encodes WebP renders its book in palette PNG, which KF8 can show',
        as_webp is not None and as_webp.fmt == 'pngc' and azw3.profile_for(paged) == paged,
        f'{as_webp and as_webp.fmt}',
    )

    up = 'http://127.0.0.1:8899/opds/v1.2'
    for label, path in (
        ('a gzip file', 'tarball.tgz'),
        ('a broken archive', 'corrupt.cbz'),
        ('an EPUB', 'epub/whole/strict'),
        ('a ranged EPUB', 'epub/ranged/loose'),
    ):
        r = await _get(c, f'/kindle-colorsoft-1-2/azw3/{encode_token(f"{up}/{path}")}.azw3')
        check(
            f'{label} is a 502, never passed through as a Kindle book',
            r.status_code == 502 and not r.content.startswith((b'\x1f\x8b', b'PK')),
            f'status={r.status_code}',
        )

    before = dict(_RANGED)
    ranged = await _get(c, f'/kindle-colorsoft-1-2/azw3/{encode_token(f"{up}/ranged/file.cbz")}.azw3')
    used = _RANGED['requests'] - before['requests']
    plain = await _get(c, f'/kindle-colorsoft-1-2/azw3/{encode_token(f"{up}/norange/file.cbz")}.azw3')

    def images_of(resp):
        return [img for p in _kf8_read(resp.content)['pages'] for img, _ in p['images']]

    check(
        'an archive read over ranges makes the same book as one fetched whole',
        ranged.status_code == plain.status_code == 200 and used > 0 and images_of(ranged) == images_of(plain),
        f'{ranged.status_code} {plain.status_code}, {used} range requests',
    )

    for prof, offered in (
        ('kindle-colorsoft-1-2', True),
        ('kindle-pw-6-7', True),
        ('kobo-clara-hd-2e-bw', False),
        ('kindle-scribe-colorsoft-webtoon', False),
    ):
        html = (await c.get(f'/{prof}/browse')).text
        links = re.findall(r'<a class="dl kf8" href="([^"]*)">Download AZW3</a>', html)
        cbz_link = _dl_href(html)
        want = [cbz_link.replace(f'/{prof}/dl/', f'/{prof}/azw3/') + '.azw3'] if offered else []
        check(
            f'the browse page {"offers" if offered else "does not offer"} an AZW3 on {prof}',
            links == want and bool(cbz_link),
            f'{links} vs {want}',
        )
    for link, want in (
        ({'type': 'application/vnd.comicbook+zip', 'href': '/f'}, True),
        ({'type': 'application/x-cbz', 'href': '/f'}, True),
        ({'type': 'application/zip', 'href': '/f'}, True),
        ({'type': 'application/x-zip-compressed', 'href': '/f'}, True),
        ({'href': '/f'}, True),
        ({'type': 'text/plain', 'href': '/book.CBZ'}, True),
        ({'type': 'application/epub+zip', 'href': '/f'}, False),
        ({'type': 'application/pdf', 'href': '/f'}, False),
        ({'type': 'application/x-cbr', 'href': '/f'}, False),
    ):
        check(
            f'an acquisition {link} {"is" if want else "is not"} offered as a Kindle book',
            web._comic_archive(link) is want,
        )

    selector = re.search(r"querySelectorAll\('([^']*)'\)", web.SCRIPT).group(1)

    def matches(classes: set[str]) -> bool:
        need = re.match(r'a((?:\.[\w-]+)*)((?::not\(\.[\w-]+\))*)$', selector)
        if not need:
            return True
        wanted = set(need.group(1).split('.')[1:])
        refused = set(re.findall(r':not\(\.([\w-]+)\)', need.group(2)))
        return wanted <= classes and not refused & classes

    check(
        'the page script takes over the AZW3 link as it does the CBZ link, to show its progress',
        matches({'dl'}) and matches({'dl', 'kf8'}),
        selector,
    )
    branch = re.search(
        r"if\(link\.classList\.contains\('kf8'\)\)location\.assign\(href\);\s*"
        r"else\{frame=document\.createElement\('iframe'\)",
        web.SCRIPT,
    )
    check(
        'and follows the AZW3 link in the page itself, as a Kindle was tried, where a CBZ downloads in a hidden frame',
        branch is not None,
    )

    kf8_href = re.search(r"contains\('kf8'\)\?link\.href\.replace\(/(.+?)/,id\+'([^']*)'\)", web.SCRIPT)

    def followed(href: str, job: str) -> str:
        if kf8_href is None:
            return f'{href}?job={job}'
        return re.sub(kf8_href.group(1), lambda m: (job + kf8_href.group(2)).replace('$&', m.group(0)), href, count=1)

    book_url = followed(f'http://proxy.test/kindle-colorsoft-1-2/azw3/{tok}.azw3', 'kf8-job-1')
    check(
        'the URL the page follows for an AZW3 still ends in .azw3, its job in the path, as the Kindle opened it',
        book_url == f'http://proxy.test/kindle-colorsoft-1-2/azw3/kf8-job-1/{tok}.azw3',
        book_url,
    )
    r = await _get(c, book_url)
    state = (await c.get('/kindle-colorsoft-1-2/dl-status/kf8-job-1')).json()
    check(
        'an AZW3 download reports its pages to the job the page watches, and then that it is done',
        r.status_code == 200 and state.get('stage') == 'done' and state.get('done') == state.get('total') == len(pages),
        f'{state}',
    )
    missing = encode_token(f'{up}/missing')
    await _get(c, followed(f'http://proxy.test/kindle-colorsoft-1-2/azw3/{missing}.azw3', 'kf8-job-2'))
    state = (await c.get('/kindle-colorsoft-1-2/dl-status/kf8-job-2')).json()
    check('and one that never arrives is reported as failed', state.get('stage') == 'error', f'{state}')


async def check_repacking_steps() -> None:
    track = _off_board()
    chunks = iter([b'', b'ab', b'', b'', b'c'])
    sent = [block async for block in app_mod._repacking(chunks, io.BytesIO(), track)]
    check(
        'a step that wrote nothing sends nothing: an empty chunk would end a chunked body',
        sent == [b'ab', b'c'],
        f'{sent}',
    )
    check('and the bytes counted are the bytes sent', track.sent == 3, f'{track.sent}')


def check(name: str, ok: bool, detail: str = '') -> None:
    (PASS if ok else FAIL).append(name)
    print(f'  {"PASS" if ok else "FAIL"}  {name}{"  " + detail if detail else ""}')


async def main() -> int:
    server = start_upstream()
    await up_client.start()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url='http://proxy.test', timeout=60) as c:
        print('feed rewriting')
        r = await c.get('/kobo-clara-hd-2e-bw/catalog')
        feed = r.text
        check('catalog served', r.status_code == 200)
        check('{pageNumber} survives', '{pageNumber}' in feed)
        check('{maxWidth} survives', '{maxWidth}' in feed)
        check('pse:count preserved', 'pse:count="3"' in feed)
        check('pse:lastRead preserved', 'pse:lastRead="2"' in feed)
        check('PSE type matches output', 'type="image/png"' in feed)
        check('no upstream host leaks', '127.0.0.1:8899' not in feed)

        pse = re.search(r'/kobo-clara-hd-2e-bw/p/([\w-]+)\?page=', feed).group(1)
        img = re.search(r'/kobo-clara-hd-2e-bw/img/([\w-]+)', feed).group(1)
        dl = re.search(r'/kobo-clara-hd-2e-bw/dl/([\w-]+)', feed).group(1)
        osd = re.search(r'/kobo-clara-hd-2e-bw/osd/([\w-]+)', feed).group(1)

        print('page rendering')
        t = time.time()
        r1 = await c.get(f'/kobo-clara-hd-2e-bw/p/{pse}', params={'page': 0, 'maxWidth': 1072})
        cold = time.time() - t
        t = time.time()
        r2 = await c.get(f'/kobo-clara-hd-2e-bw/p/{pse}', params={'page': 0, 'maxWidth': 1072})
        warm = time.time() - t
        w, h, _levels = grey_levels(r1.content)
        check('png returned', r1.headers['content-type'] == 'image/png')
        check('fits panel box', w <= 1072 and h <= 1448, f'{w}x{h}')
        check(
            'levels are real greys',
            set(
                np.unique(
                    np.ndarray(
                        buffer=pyvips.Image.new_from_buffer(r1.content, '').write_to_memory(),
                        dtype=np.uint8,
                        shape=(h, w),
                    )
                )
            )
            <= {i * 17 for i in range(16)},
        )

        flat = dataclasses.replace(
            profiles.PROFILES['kobo-clara-hd-2e-bw'],
            autocrop=False,
            black=0,
            white=255,
            gamma=1.0,
            usm_amount=0.0,
        )
        ramp = np.tile(np.linspace(0, 255, 1200, dtype=np.uint8), (1600, 1))
        ramp_png = pyvips.Image.new_from_memory(ramp.tobytes(), 1200, 1600, 1, 'uchar').pngsave_buffer()
        mean4 = pyvips.Image.new_from_buffer(pipeline.render_page(ramp_png, flat)[0], '').avg()
        mean8 = pyvips.Image.new_from_buffer(
            pipeline.render_page(ramp_png, dataclasses.replace(flat, fmt='png8'))[0], ''
        ).avg()
        check(
            '4-bit tones match 8-bit',
            abs(mean4 - mean8) < 6,
            f'png4={mean4:.1f} png8={mean8:.1f}',
        )
        check('cache hit identical', r1.content == r2.content)
        check('cache hit is fast', warm < cold / 5, f'cold={cold * 1000:.0f}ms warm={warm * 1000:.0f}ms')

        for _ in range(200):
            if all(task.done() for task in app_mod.prefetcher._tasks):
                break
            await asyncio.sleep(0.05)
        t = time.time()
        r3 = await c.get(f'/kobo-clara-hd-2e-bw/p/{pse}', params={'page': 1, 'maxWidth': 1072})
        pf = time.time() - t
        check('next page prefetched', r3.status_code == 200 and pf < 0.2, f'{pf * 1000:.0f}ms')
        for _ in range(200):
            if all(task.done() for task in app_mod.prefetcher._tasks):
                break
            await asyncio.sleep(0.05)

        clara = profiles.PROFILES['kobo-clara-hd-2e-bw']
        tpl = rewrite.decode_token(pse)
        key1 = cache_mod.render_key(
            tpl.replace('{pageNumber}', '1').replace('{maxWidth}', str(max(clara.width, 1072))), clara, 1072
        )
        url1 = tpl.replace('{pageNumber}', '1').replace('{maxWidth}', str(max(clara.width, 1072)))
        reads = []
        real_get = app_mod.cache.get

        def get(key):
            reads.append(key)
            return real_get(key)

        with mock.patch.object(app_mod.cache, 'get', get):
            await app_mod._prefetch(url1, clara, 1072, {}, key1)
            skipped = list(reads)
            await app_mod._prefetch(url1, clara, 1072, {}, '0' * 64)
        check('premise: the next page is in the cache', app_mod.cache.has(key1))
        check('premise: a prefetch the cache check lets through reads the cache', key1 in reads, f'{len(reads)} reads')
        check('a page already in the cache is not prefetched again', not skipped, f'{len(skipped)} reads')

        r = await c.get(f'/kobo-clara-hd-2e-bw/p/{pse}', params={'page': 0, 'maxWidth': 600})
        w2, _, _ = grey_levels(r.content)
        check('maxWidth clamps down', w2 <= 600, f'width={w2}')

        print('covers, search, download')
        r = await c.get(f'/kobo-clara-hd-2e-bw/img/{img}')
        check('cover shrunk', r.status_code == 200 and len(r.content) < 30_000, f'{len(r.content)}B')

        r = await c.get(f'/kobo-clara-hd-2e-bw/osd/{osd}')
        check('{searchTerms} survives', '{searchTerms}' in r.text)
        found = re.search(r'/kobo-clara-hd-2e-bw/s/([\w-]+)\?q=', r.text)
        check('and its template goes through the proxy', found is not None, r.text[:80])
        r = await c.get(f'/kobo-clara-hd-2e-bw/s/{found.group(1) if found else "x"}', params={'q': 'sample query'})
        check('search term reaches upstream', 'hits:sample query' in r.text)

        raw = await c.get(f'/passthrough/dl/{dl}')
        packed = await c.get(f'/kobo-clara-hd-2e-bw/dl/{dl}')
        names = zipfile.ZipFile(io.BytesIO(packed.content)).namelist()
        check(
            'repack shrinks volume',
            len(packed.content) < len(raw.content) / 4,
            f'{len(raw.content)} -> {len(packed.content)}',
        )
        check('metadata kept in repack', 'ComicInfo.xml' in names)
        check('all pages kept', sum(n.endswith('.png') for n in names) == 3)

        print('kaleido 3 colour path')
        r = await c.get('/kindle-scribe-colorsoft/catalog')
        feed_c = r.text
        check('colour feed advertises png', 'type="image/png"' in feed_c)
        pse_c = re.search(r'/kindle-scribe-colorsoft/p/([\w-]+)\?page=', feed_c).group(1)

        col = await c.get(f'/kindle-scribe-colorsoft/p/{pse_c}', params={'page': 100})
        mon = await c.get(f'/kindle-scribe-colorsoft/p/{pse_c}', params={'page': 50})
        cw, ch, cb, cc = describe(col.content)
        mw, mh, mb, _ = describe(mon.content)
        check('colour page stays colour', cb >= 3, f'bands={cb}')
        ksc = profiles.PROFILES['kindle-scribe-colorsoft']
        check(
            'colour fills panel',
            (cw, ch) == (ksc.width, ksc.height),
            f'{cw}x{ch}, profile says {ksc.width}x{ksc.height}',
        )
        src_chroma = describe(fake_colour_page(2400, 3200))[3]
        check('saturation boosted', cc > src_chroma, f'{src_chroma:.1f} -> {cc:.1f}')
        check('grey page routed to mono', mb == 1, f'bands={mb}')
        check('mono route keeps full luma res', mw > 1800 and mw >= cw - 2, f'mono {mw}x{mh} vs colour {cw}x{ch}')
        check('mono route is 4-bit', grey_levels(mon.content)[2] <= 16)
        check('one MIME for both paths', col.headers['content-type'] == mon.headers['content-type'] == 'image/png')
        check(
            'colour cover stays colour', describe((await c.get(f'/kindle-scribe-colorsoft/img/{img}')).content)[2] >= 3
        )

        print('opds 2.0 and readium manifests')
        r = await c.get(
            '/kobo-clara-hd-2e-bw/f/' + encode_token('http://127.0.0.1:8899/opds/nego'),
            headers={'accept': 'application/opds+json, application/atom+xml, */*'},
        )
        check(
            'Accept forwarded (negotiation works)', 'opds+json' in r.headers['content-type'], r.headers['content-type']
        )
        v2 = r.json()
        check('v2 self link rewritten', '/kobo-clara-hd-2e-bw/f/' in v2['links'][0]['href'])
        srch = next(x for x in v2['links'] if x.get('rel') == 'search')
        check(
            'form-style search normalised', '{query}' in srch['href'] and '{?query}' not in srch['href'], srch['href']
        )
        check('search link stays templated', srch.get('templated') is True)
        check('v2 cover routed to img', '/kobo-clara-hd-2e-bw/img/' in v2['publications'][0]['images'][0]['href'])
        check(
            'v2 acquisition routed to dl',
            any('/kobo-clara-hd-2e-bw/dl/' in x['href'] for x in v2['publications'][0]['links']),
        )

        stok = re.search(r'/kobo-clara-hd-2e-bw/s/([\w-]+)', srch['href']).group(1)
        r = await c.get(
            f'/kobo-clara-hd-2e-bw/s/{stok}',
            params={'query': 'sample query'},
            headers={'accept': 'application/opds+json'},
        )
        check('v2 search term reaches upstream', 'v2hits:sample query' in r.text, r.text[:60])

        mtok = encode_token('http://127.0.0.1:8899/opds/v2/books/7/manifest')
        man = (await c.get(f'/kindle-scribe-colorsoft/f/{mtok}')).json()
        check('divina manifest rewritten', '127.0.0.1' not in json.dumps(man))
        ro = man['readingOrder']
        check('readingOrder routed to /pf/', all('/kindle-scribe-colorsoft/pf/' in e['href'] for e in ro))
        check('readingOrder type set to output mime', all(e['type'] == 'image/png' for e in ro))
        check('stale width/height dropped', all('width' not in e and 'height' not in e for e in ro))
        check('manifest cover still /img/', '/kindle-scribe-colorsoft/img/' in man['images'][0]['href'])

        pf = re.search(r'/pf/([\w-]+)', ro[0]['href']).group(1)
        r = await c.get(f'/kindle-scribe-colorsoft/pf/{pf}')
        pw, ph, _pb, _ = describe(r.content)
        check('readingOrder page rendered at panel size', pw > 1800, f'{pw}x{ph}')

        etok = encode_token('http://127.0.0.1:8899/opds/v2/books/8/manifest')
        eman = (await c.get(f'/kobo-clara-hd-2e-bw/f/{etok}')).json()
        check(
            'epub readingOrder NOT sent to image pipeline',
            '/kobo-clara-hd-2e-bw/dl/' in eman['readingOrder'][0]['href'],
            eman['readingOrder'][0]['href'].split('/kobo-clara-hd-2e-bw/')[-1][:6],
        )
        check('css resource passed through', '/kobo-clara-hd-2e-bw/dl/' in eman['resources'][0]['href'])
        check('image resource still rendered', '/kobo-clara-hd-2e-bw/pf/' in eman['resources'][1]['href'])
        ctok = re.search(r'/dl/([\w-]+)', eman['readingOrder'][0]['href']).group(1)
        r = await c.get(f'/kobo-clara-hd-2e-bw/dl/{ctok}')
        check('xhtml chapter served untouched', 'chapter one' in r.text)

        print('HEAD')
        from inksetter import app as _app

        feed_tok = encode_token('http://127.0.0.1:8899/opds/v1.2/catalog')
        for label, path in (
            ('status', '/status'),
            ('index', '/'),
            ('catalog', '/kobo-clara-hd-2e-bw/catalog'),
            ('feed', f'/kobo-clara-hd-2e-bw/f/{feed_tok}'),
            ('osd', f'/kobo-clara-hd-2e-bw/osd/{osd}'),
            ('page', f'/kobo-clara-hd-2e-bw/p/{pse}?page=1'),
            ('cover', f'/kobo-clara-hd-2e-bw/img/{img}'),
            ('download', f'/kobo-clara-hd-2e-bw/dl/{dl}'),
        ):
            r = await c.request('HEAD', path)
            check(f'HEAD {label} is not 405', r.status_code == 200, f'status={r.status_code}')
            check(f'HEAD {label} has no body', not r.content, f'{len(r.content)} bytes')

        await c.get(f'/kobo-clara-hd-2e-bw/p/{pse}?page=2')
        g = await c.get(f'/kobo-clara-hd-2e-bw/p/{pse}?page=2')
        h = await c.request('HEAD', f'/kobo-clara-hd-2e-bw/p/{pse}?page=2')
        keys = ('content-type', 'content-length')
        check(
            'HEAD on a page reports the same headers as GET',
            {k: g.headers.get(k) for k in keys} == {k: h.headers.get(k) for k in keys},
            f'GET={ {k: g.headers.get(k) for k in keys} } HEAD={ {k: h.headers.get(k) for k in keys} }',
        )

        ptok2 = encode_token('http://127.0.0.1:8899/opds/v1.2/plain.cbz')
        hg = await c.get(f'/kobo-clara-hd-2e-bw/dl/{ptok2}')
        hh = await c.request('HEAD', f'/kobo-clara-hd-2e-bw/dl/{ptok2}')
        check(
            'HEAD on a download matches the GET content-type',
            hh.headers.get('content-type') == hg.headers.get('content-type') == 'application/vnd.comicbook+zip',
            f'HEAD={hh.headers.get("content-type")!r} GET={hg.headers.get("content-type")!r}',
        )
        check(
            'HEAD on a download sends NO content-length, not 0',
            'content-length' not in {k.lower() for k in hh.headers},
            f'content-length={hh.headers.get("content-length")!r}',
        )

        check(
            'a HEAD does not mistake gzip for a zip',
            not cbz.probably_zip('http://x/f.tgz', 'application/gzip'),
        )
        check(
            'a HEAD recognises a comic archive by type',
            cbz.probably_zip('http://x/f', 'application/vnd.comicbook+zip; charset=binary'),
        )
        check('a HEAD recognises a comic archive by name', cbz.probably_zip('http://x/BOOK.CBZ', 'text/plain'))

        for raw, want in (('7', 7), ('0', 0), ('-5', 0), ('{pageNumber}', 0), ('', 0), ('12x', 0)):
            check(f'_query_int({raw!r}) -> {want}', _app._query_int(raw) == want, f'got {_app._query_int(raw)}')

        for label, target, want in (
            ('upstream 5xx', 'http://127.0.0.1:8899/opds/v1.2/upstream500', 502),
            ('upstream 4xx', 'http://127.0.0.1:8899/opds/v1.2/missing', 404),
            ('blocked host', 'http://169.254.169.254/latest/', 403),
        ):
            r = await c.request('HEAD', '/kobo-clara-hd-2e-bw/dl/' + encode_token(target))
            check(f'HEAD forwards {label}', r.status_code == want, f'status={r.status_code} want={want}')
        r = await c.request('HEAD', '/kobo-clara-hd-2e-bw/dl/!!!not-base64!!!')
        check('HEAD on a malformed token is 400', r.status_code == 400, f'status={r.status_code}')
        r = await c.request('HEAD', '/nope/catalog')
        check('HEAD on an unknown profile is 404', r.status_code == 404, f'status={r.status_code}')

        print('guards')
        r = await c.get('/nope/catalog')
        check('unknown profile 404', r.status_code == 404)
        r = await c.get('/kobo-clara-hd-2e-bw/f/' + encode_token('http://169.254.169.254/latest/'))
        check('SSRF blocked', r.status_code == 403)
        r = await c.get('/status')
        pyproject = (pathlib.Path(entry.__file__).parents[1] / 'pyproject.toml').read_text(encoding='utf-8')
        version = tomllib.loads(pyproject)['project']['version']
        shown = r.json().get('version')
        check('the status page carries the pyproject version', shown == version, f'{shown}')
        for path in ('/healthz', '/openapi.json', '/docs', '/redoc'):
            r = await c.get(path)
            check(f'{path} is not served', r.status_code == 404, f'status={r.status_code}')

        print('regressions')

        r = await c.get('/kobo-clara-hd-2e-bw/f/' + encode_token('http://127.0.0.1:8899/opds/v1.2/redirect'))
        check('SSRF blocked across a redirect', r.status_code == 403, f'status={r.status_code}')

        from inksetter.opds import upstream as _upmod

        with socket.socket() as _probe:
            _probe.bind(('127.0.0.1', 0))
            dead_port = _probe.getsockname()[1]
        dead = f'http://0.0.0.0:{dead_port}/opds'
        with _catalog(_upmod, dead):
            for label, route in (
                ('feed', 'f'),
                ('page', 'p'),
                ('image', 'img'),
                ('download', 'dl'),
            ):
                r = await _get(c, f'/kobo-clara-hd-2e-bw/{route}/' + encode_token(f'{dead}/x.cbz'))
                check(
                    f'an unreachable upstream is 502 on the {label} route',
                    r.status_code == 502,
                    f'status={r.status_code} body={r.text[:60]}',
                )
                check(
                    f'...and says so rather than blaming the proxy ({label})',
                    'unreachable' in r.text,
                    r.text[:60],
                )

        with _catalog(app_mod, ''), _catalog(_upmod, ''):
            for route in ('catalog', 'browse'):
                r = await _get(c, f'/kobo-clara-hd-2e-bw/{route}')
                check(
                    f'with no catalog set, /{route} says so in a 500',
                    r.status_code == 500 and 'UPSTREAM_CATALOG' in r.text,
                    f'status={r.status_code} {r.text[:70]}',
                )

        for label, tok in (('not base64', '!!!not-base64!!!'), ('bad utf-8', '_w==')):
            r = await c.get(f'/kobo-clara-hd-2e-bw/f/{tok}')
            check(f'malformed token ({label}) is 400', r.status_code == 400, f'status={r.status_code}')

        gz = encode_token('http://127.0.0.1:8899/opds/v1.2/gz/file.cbz')
        r = await c.get(f'/passthrough/dl/{gz}')
        check(
            'content-length matches the decoded body',
            r.headers.get('content-length') == str(len(r.content)),
            f'header={r.headers.get("content-length")!r} body={len(r.content)}',
        )
        check(
            'compressed download is still a valid zip',
            'ComicInfo.xml' in zipfile.ZipFile(io.BytesIO(r.content)).namelist(),
        )
        check(
            'byte ranges are not advertised (no route honours them)',
            'accept-ranges' not in r.headers,
            f'keys={sorted(r.headers)}',
        )

        r = await c.get(f'/passthrough/img/{img}')
        check(
            'passthrough leaves covers untouched',
            r.content == fake_page(0),
            f'{len(r.content)}B vs source {len(fake_page(0))}B',
        )

        ctx = rewrite.Ctx(
            profile='kobo-clara-hd-2e-bw', public_base='http://proxy.test', base_url='http://127.0.0.1:8899/m'
        )
        nested = json.loads(
            rewrite.rewrite_json(
                json.dumps(
                    {
                        'readingOrder': [
                            {
                                'href': '/p1.jpg',
                                'type': 'image/jpeg',
                                'links': [{'href': '/chapters', 'rel': 'collection', 'type': 'application/opds+json'}],
                            }
                        ]
                    }
                ).encode(),
                ctx,
                'image/png',
            )
        )
        check(
            'nav link nested in readingOrder stays a feed',
            '/kobo-clara-hd-2e-bw/f/' in nested['readingOrder'][0]['links'][0]['href'],
            nested['readingOrder'][0]['links'][0]['href'].split('clara')[-1][:6],
        )

        alt = json.loads(
            rewrite.rewrite_json(
                json.dumps(
                    {
                        'readingOrder': [
                            {
                                'href': '/p1.jpg',
                                'type': 'image/jpeg',
                                'alternate': [{'href': '/p1-lo.jpg', 'type': 'image/jpeg'}],
                            }
                        ]
                    }
                ).encode(),
                ctx,
                'image/png',
            )
        )
        check(
            'alternate encoding of a page stays a page',
            '/kobo-clara-hd-2e-bw/pf/' in alt['readingOrder'][0]['alternate'][0]['href'],
            alt['readingOrder'][0]['alternate'][0]['href'].split('clara')[-1][:6],
        )

        check(
            'templated acquisition stays a download',
            rewrite.classify(
                'http://opds-spec.org/acquisition', 'application/vnd.comicbook+zip', '/books/7/file{?format}'
            )
            == 'dl',
        )

        CREDS_SEEN.clear()
        r = await c.get(
            '/kobo-clara-hd-2e-bw/dl/' + encode_token('http://127.0.0.1:8899/opds/v1.2/sidehop'),
            headers={'authorization': 'Basic c2VjcmV0', 'cookie': 'session=abc'},
        )
        check('cross-origin redirect is refused', r.status_code == 403, f'status={r.status_code}')
        check(
            'nothing at all reaches the other origin',
            not CREDS_SEEN,
            f'target saw {CREDS_SEEN!r}',
        )

        CREDS_SEEN.clear()
        await c.get(
            '/kobo-clara-hd-2e-bw/dl/' + encode_token('http://127.0.0.1:8899/opds/v1.2/collect'),
            headers={'authorization': 'Basic c2VjcmV0'},
        )
        check(
            'Authorization kept on the origin it was meant for',
            CREDS_SEEN.get('authorization') == 'Basic c2VjcmV0',
            f'target saw {CREDS_SEEN.get("authorization")!r}',
        )

        for label, path in (('empty', 'empty-feed'), ('binary', 'binary-feed')):
            r = await _get(c, '/kobo-clara-hd-2e-bw/f/' + encode_token(f'http://127.0.0.1:8899/opds/v1.2/{path}'))
            check(
                f'{label} body under a feed content-type is not a 500', r.status_code < 500, f'status={r.status_code}'
            )

        opened: list = []
        real_repack = cbz.repack_iter
        with mock.patch.object(cbz, 'repack_iter', lambda *a, **k: opened.append(a) or real_repack(*a, **k)):
            r = await c.get('/kobo-clara-hd-2e-bw/dl/' + encode_token('http://127.0.0.1:8899/opds/v1.2/tarball.tgz'))
        as_sent = r.content[:2] == b'\x1f\x8b' and gzip.decompress(r.content) == b'definitely not a zip'
        check(
            'gzip is not mistaken for a zip: it is never opened as one, and goes out as it came',
            r.status_code == 200 and not opened and as_sent,
            f'status={r.status_code}, opened as a zip {len(opened)} time(s), body as sent: {as_sent}',
        )
        r = await c.get('/kobo-clara-hd-2e-bw/dl/' + encode_token('http://127.0.0.1:8899/opds/v1.2/corrupt.cbz'))
        check(
            'corrupt archive falls back to passthrough',
            r.status_code == 200 and r.content.startswith(b'PK\x03\x04'),
            f'status={r.status_code}',
        )

        before = dict(_RANGED)
        ranged = await c.get(
            '/kobo-clara-hd-2e-bw/dl/' + encode_token('http://127.0.0.1:8899/opds/v1.2/ranged/file.cbz')
        )
        used = _RANGED['requests'] - before['requests']
        whole = _RANGED['whole'] - before['whole']
        plain = await c.get(
            '/kobo-clara-hd-2e-bw/dl/' + encode_token('http://127.0.0.1:8899/opds/v1.2/norange/file.cbz')
        )
        check('a range download succeeds', ranged.status_code == 200, f'status={ranged.status_code}')
        check('so does one that must fall back', plain.status_code == 200, f'status={plain.status_code}')
        check(
            'the range path was actually taken, with no whole-file fetch',
            used > 0 and whole == 0,
            f'{used} range requests, {whole} whole-file fetches',
        )

        zr = zipfile.ZipFile(io.BytesIO(ranged.content))
        zp = zipfile.ZipFile(io.BytesIO(plain.content))
        check('both archives are valid', zr.testzip() is None and zp.testzip() is None)
        check(
            'the two paths list the same entries, in the same order',
            zr.namelist() == zp.namelist(),
            f'{zr.namelist()} vs {zp.namelist()}',
        )
        differing = [n for n in zr.namelist() if zr.read(n) != zp.read(n)]
        check(
            'and every entry is byte-for-byte identical',
            not differing,
            f'differ: {differing}',
        )
        check(
            'a repacked range download still sends no content-length',
            'content-length' not in {k.lower() for k in ranged.headers},
            f'{ranged.headers.get("content-length")!r}',
        )

        r = await c.get('/kobo-clara-hd-2e-bw/f/' + encode_token('http://127.0.0.1:8899/opds/v1.2/withicon'))
        check('feed with an icon still serves', r.status_code == 200, f'status={r.status_code}')
        check(
            'no upstream credential survives in the feed text',
            'SECRETKEY123' not in r.text,
            r.text[:90],
        )
        for tag in ('icon', 'logo'):
            m = re.search(rf'<{tag}>([^<]*)</{tag}>', r.text)
            check(
                f'<{tag}> is rewritten through the proxy',
                bool(m) and '/kobo-clara-hd-2e-bw/img/' in m.group(1),
                (m.group(1)[:70] if m else 'element gone'),
            )

        for label, path in (('undecodable', 'notanimage'), ('empty body', 'emptyimage')):
            r = await _get(c, '/kobo-clara-hd-2e-bw/p/' + encode_token(f'http://127.0.0.1:8899/opds/v1.2/{path}'))
            check(
                f'{label} upstream page is 502, not 500',
                r.status_code == 502,
                f'status={r.status_code} {r.text[:60]}',
            )
        for prof in ('kobo-clara-hd-2e-bw', 'kindle-colorsoft-1-2'):
            r = await _get(c, f'/{prof}/p/' + encode_token('http://127.0.0.1:8899/opds/v1.2/halfimage'))
            check(
                f'a page that fails mid-decode is 502, not 500 ({prof})',
                r.status_code == 502,
                f'status={r.status_code} {r.text[:60]}',
            )
        for label, route, path in (
            ('a feed', 'f', 'badgzip.xml'),
            ('a page', 'p', 'badgzip.jpg'),
            ('a download', 'dl', 'badgzip.cbz'),
        ):
            r = await _get(
                c, f'/kobo-clara-hd-2e-bw/{route}/' + encode_token(f'http://127.0.0.1:8899/opds/v1.2/{path}')
            )
            said = r.text[:70]
            check(f'{label} the upstream garbles is 502, not 500', r.status_code == 502, f'{r.status_code} {said}')
            if route == 'p':
                check('and it is not called unreachable', 'unreachable' not in said and 'badly' in said, said)
        for label, route, path in (
            ('a feed that redirects to a malformed URL', 'f', 'bad-location'),
            ('a download that redirects to a malformed URL', 'dl', 'bad-location'),
            ('a JSON feed nested too deep to rewrite', 'f', 'deep-json'),
        ):
            tok = encode_token(f'http://127.0.0.1:8899/opds/v1.2/{path}')
            r = await _get(c, f'/kobo-clara-hd-2e-bw/{route}/{tok}')
            check(f'{label} is 502, not 500', r.status_code == 502, f'status={r.status_code} {r.text[:70]}')
        tok = encode_token('http://127.0.0.1:8899/opds/v1.2/series?search={searchTerms}')
        r = await _get(c, f'/kobo-clara-hd-2e-bw/s/{tok}?q=' + '+' * 30000)
        check(
            'a search term that fills in past any URL httpx will take is 502, not 500',
            r.status_code == 502,
            f'status={r.status_code} {r.text[:70]}',
        )
        r = await _get(c, '/kobo-clara-hd-2e-bw/p/' + encode_token('http://127.0.0.1:8899/opds/v1.2/upstream500'))
        check('upstream 5xx becomes 502', r.status_code == 502, f'status={r.status_code}')
        r = await c.get('/kobo-clara-hd-2e-bw/p/' + encode_token('http://127.0.0.1:8899/opds/v1.2/missing'))
        check('upstream 4xx is forwarded as itself', r.status_code == 404, f'status={r.status_code}')

        from inksetter.imaging.pipeline import UnreadableImage as _Unreadable

        try:
            pipeline.render_page(b'<html>no</html>', profiles.PROFILES['kobo-clara-hd-2e-bw'])
            check('an unreadable page raises UnreadableImage', False, 'no error raised')
        except _Unreadable as exc:
            check('an unreadable page raises UnreadableImage', True, str(exc)[:50])
        except Exception as exc:
            check('an unreadable page raises UnreadableImage', False, f'{type(exc).__name__}')

        check(
            'repacked download sends no content-length',
            'content-length' not in {k.lower() for k in hg.headers},
            f'content-length={hg.headers.get("content-length")!r}',
        )

        r = await c.get(f'/kobo-clara-hd-2e-bw/p/{pse}', params={'page': '{pageNumber}', 'maxWidth': '{maxWidth}'})
        check(
            'unsubstituted placeholders still serve page 0',
            r.status_code == 200 and r.headers['content-type'] == 'image/png',
            f'status={r.status_code}',
        )
        r = await c.get(f'/kindle-scribe-colorsoft/pf/{pf}', params={'maxWidth': '{maxWidth}'})
        check('/pf/ tolerates an unsubstituted maxWidth', r.status_code == 200, f'status={r.status_code}')

        print('webtoon profiles do not stream')
        await check_no_stream(c)

        print('malformed input')
        await check_malformed_input(c)

        print('epub downloads')
        await check_epub(c)

        print('security')
        await check_security(c)
        print('failing closed')
        await check_fail_closed(c)

        print('http edges')
        await check_http_edges(c)

        print('browse pages')
        await check_browse(c)
        await check_parts_download(c)
        await check_trail(c)
        await check_logo(c)
        check_grid_columns()
        await check_landing_groups(c)
        await check_reachable_urls(c)

        print('download progress')
        check_repack_progress()
        check_cover_on_the_pool()
        check_job_board()
        check_progress_script()
        await check_repacking_steps()

        print('kindle books')
        check_azw3_book()
        await check_azw3_download(c)

        print('status page')
        await check_status(c)

        print('progress sync')
        await check_kosync(c)
        await check_kavita_redirect()
        await check_kavita_stream(c)
        await check_kavita_resume(c)
        await check_kavita_mirror(c)
        check_raw_redacted()
        await check_komga_mirror(c)

        print('cache trim')
        await check_trim_aside(c)

    print('repack + profile config')
    jc = dataclasses.replace(profiles.PROFILES['kindle-scribe-colorsoft'], fmt='jpegc', auto_mono=False)
    zf = zipfile.ZipFile(io.BytesIO(b''.join(cbz.repack_iter(io.BytesIO(_cbz_bytes(2)), jc))))
    pages = [n for n in zf.namelist() if n[0].isdigit()]
    check('jpegc repack names JPEG pages .jpg', pages and all(n.endswith('.jpg') for n in pages), f'{pages}')
    check('jpegc repack really contains JPEG', all(zf.read(n)[:3] == b'\xff\xd8\xff' for n in pages))
    zf4 = zipfile.ZipFile(
        io.BytesIO(b''.join(cbz.repack_iter(io.BytesIO(_cbz_bytes(2)), profiles.PROFILES['kobo-clara-hd-2e-bw'])))
    )
    check('png4 repack still names pages .png', all(n.endswith('.png') for n in zf4.namelist() if n[0].isdigit()))
    check_junk_entries()

    bomb = io.BytesIO()
    with zipfile.ZipFile(bomb, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('big.jpg', bytes(8 * 1024**2))
    try:
        b''.join(cbz.repack_iter(io.BytesIO(bomb.getvalue()), profiles.PROFILES['kobo-clara-hd-2e-bw']))
        check('a highly compressible archive is no longer refused', True)
    except ValueError as exc:
        check('a highly compressible archive is no longer refused', False, str(exc)[:52])

    from inksetter.cache import render_key as _rk

    _a = profiles.PROFILES['kobo-libra-h2o-2']
    check(
        'renamed clone of a profile shares its cache key',
        _rk('http://u/p', _a, None) == _rk('http://u/p', dataclasses.replace(_a, name='clone'), None),
    )

    print('fit + upscale')
    check_fit_and_upscale()
    print('descreen')
    check_descreen()
    print('dither ties')
    check_dither_ties()
    print('path awareness')
    check_path_awareness()
    print('mask cache + padding')
    check_mask_cache_and_padding()
    print('unsharp scaling')
    check_unsharp_scaling()
    print('defringe')
    check_defringe()
    print('upstream CA')
    await check_upstream_ca()
    print('logging')
    check_logging()
    print('host allow-list normalisation')
    check_host_normalisation()
    print('cache accounting')
    check_cache_accounting()
    print('module boundary')
    check_module_boundary()
    print('seam defects')
    check_seam_defects()
    print('search templates')
    check_search_templates()
    print('rounding and bit depth')
    check_rounding()
    check_bit_depth()
    print('lazy decode')
    check_lazy_decode()
    print('webtoon re-slicing')
    check_reslice()
    check_strip_scale_max()
    check_reslice_edges()
    check_strip_lettering()
    check_strip_fill()
    check_strip_empty()
    check_strip_decode_ahead()
    print('no gutter in reach')
    check_strip_rescue()
    print('split artwork')
    check_strip_plan()
    print('profile config')
    check_family_duplicates()
    check_profile_config()
    print('profile source')
    check_profile_source()
    print('profile geometry')
    check_every_profile_geometry()
    print('fft backend')
    check_fft_backend()
    print('fft padding')
    check_fft_padding()
    print('big-panel cap')
    check_big_panel_cap()
    print('pipeline version')
    check_pipeline_version()
    print('png compression')
    check_png_compression()
    print('upscale kernel')
    check_upscale_kernel()
    print('comicinfo')
    await check_comicinfo()
    print('png effort')
    check_png_effort()
    check_webp_colour()
    print('palette pin')
    check_palette_pin()
    check_palette_quantiser()
    print('colour pad ring')
    check_colour_pad_ring()
    check_cut_margin_pad()
    print('deblock')
    check_deblock()
    print('parts')
    check_parts_core()
    check_parts_feed()
    print('webtoon pad')
    check_webtoon_pad()
    print('gutter pad')
    check_gutter_pad()
    print('ground pad')
    check_ground_read()
    check_ground_pad()
    check_strip_paper()
    print('strip width')
    check_strip_width()
    print('pad seam')
    check_pad_seam()
    print('edge lines')
    check_edge_line()
    print('autocrop')
    check_dark_margin_crop()
    check_mono_one_band()
    check_autocrop_open()
    print('strip folio')
    check_strip_folio()
    print('cover delivery')
    check_cover_delivery()
    check_cover_token()
    print('concurrency defaults')
    check_concurrency_defaults()
    check_cpu_budget()
    print('cache default')
    check_cache_default()
    print('settings file')
    check_settings_file()
    print('parallel repack')
    check_repack_parallel()
    check_slow_head()
    print('range repack')
    check_range_repack()
    print('streamed repack')
    check_repack_streaming()
    print('repack slot')
    await check_repack_slot()

    await up_client.stop()
    server.should_exit = True
    print(f'\n{len(PASS)} passed, {len(FAIL)} failed')
    if FAIL:
        print('failed:', ', '.join(FAIL))
    return 1 if FAIL else 0


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))
