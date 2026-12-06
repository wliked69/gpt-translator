"""用标准库绘制六瓣旋涡花结，并生成窗口徽章和四尺寸 Windows 图标。"""

from math import ceil, cos, hypot, pi, sin, sqrt
from pathlib import Path
import struct
import zlib


ASSETS = Path(__file__).resolve().parent / "assets"
ICON_PATH = ASSETS / "app_icon.ico"
BADGE_PATH = ASSETS / "app_badge.png"
SIZES = (16, 32, 48, 256)
IRIS = (110, 93, 148)
LILAC = (184, 170, 214)


def _mix(start, end, amount):
    return tuple(round(a + (b - a) * amount) for a, b in zip(start, end))


def _curve(start, segments):
    """展开三次贝塞尔曲线，保留相邻线段的切线。"""
    points = [start]
    for a, b, end in segments:
        for i in range(1, 25):
            t = i / 24
            u = 1 - t
            points.append(tuple(u**3 * p + 3*u*u*t * q + 3*u*t*t * r + t**3 * s
                                for p, q, r, s in zip(start, a, b, end)))
        start = end
    return points


def _ribbon(points, width):
    left, right = [], []
    for i, (x, y) in enumerate(points):
        a, b = points[max(0, i - 1)], points[min(i + 1, len(points) - 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        k = width / (2 * hypot(dx, dy))
        left.append((x - dy*k, y + dx*k))
        right.append((x + dy*k, y - dx*k))
    return left + right[::-1]


def _png(size):
    samples = 8 if size <= 48 else 4
    side = size * samples
    scale = side / 100
    rows = [bytearray(side * 4) for _ in range(side)]

    def span(y, x1, x2, rgb):
        start = max(0, ceil(x1 * scale - .5))
        end = min(side, ceil(x2 * scale - .5))
        if start < end:
            rows[y][4*start:4*end] = bytes((*rgb, 255)) * (end - start)

    def tile(inset, radius, top, bottom):
        for j in range(side):
            y = (j + .5) / scale
            if inset <= y < 100 - inset:
                dy = max(inset + radius - y, y - (100 - inset - radius), 0)
                edge = inset + radius - sqrt(max(0, radius**2 - dy**2))
                span(j, edge, 100 - edge, _mix(top, bottom, y / 100))

    def polygon(points, color):
        edges = tuple(zip(points, points[1:] + points[:1]))
        first = max(0, ceil(min(y for _, y in points) * scale - .5))
        last = min(side, ceil(max(y for _, y in points) * scale - .5))
        for j in range(first, last):
            y = (j + .5) / scale
            cuts = sorted(x1 + (x2-x1) * (y-y1) / (y2-y1) for (x1, y1), (x2, y2) in edges
                          if min(y1, y2) <= y < max(y1, y2))
            for a, b in zip(cuts[::2], cuts[1::2]):
                span(j, a, b, color)

    tile(1.4, 21, LILAC, (151, 132, 181))
    tile(3.3 if size > 16 else 5, 19, (255, 255, 255), (230, 222, 244))
    for x in (16, 84):
        for y in (16, 84):
            polygon([(x, y-5), (x+1, y-1), (x+3.7, y), (x+1, y+1), (x, y+5),
                     (x-1, y+1), (x-3.7, y), (x-1, y-1)], LILAC)

    # 每瓣绕过外缘再折回相邻花心。最后补上交叉处的上层丝带，使六个压叠处一致。
    strand = _curve((0, -6), [
        ((-2, -14), (-19, -14), (-16, -26)),
        ((-12, -40), (9, -39), (15, -26)),
        ((20, -16), (12, -8), (3*sqrt(3), -3)),
    ])
    paths = []
    for i in range(6):
        angle = i * pi / 3
        paths.append([(50 + x*cos(angle) - y*sin(angle), 50 + x*sin(angle) + y*cos(angle)) for x, y in strand])
    width = 7.8 if size <= 32 else 6.1
    for pieces in (paths, [points[11:36] for points in paths]):
        for path in pieces:
            polygon(_ribbon(path, width), IRIS)
            if size > 16:
                polygon(_ribbon(path, width * (.25 if size == 32 else .43)), (235, 228, 246))
    polygon([(50, 46.8), (52.6, 50), (50, 53.2), (47.4, 50)], IRIS)

    # 对透明边缘按实际覆盖率取色，避免缩小后出现黑边。
    raw = bytearray()
    area = samples**2
    for y in range(0, side, samples):
        raw.append(0)
        for x in range(0, side, samples):
            block = b"".join(row[4*x:4*(x+samples)] for row in rows[y:y+samples])
            count = block[3::4].count(255)
            if count:
                raw.extend(round(sum(block[channel::4]) / count) for channel in range(3))
                raw.append(round(255 * count / area))
            else:
                raw.extend(b"\0\0\0\0")

    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    header = struct.pack(">2I5B", size, size, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def build_icon(path=ICON_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [_png(size) for size in SIZES]
    offset = 6 + 16 * len(images)
    directory = bytearray(struct.pack("<3H", 0, 1, len(images)))
    for size, png in zip(SIZES, images):
        directory.extend(struct.pack("<4B2H2I", size % 256, size % 256, 0, 0, 1, 32, len(png), offset))
        offset += len(png)
    path.write_bytes(directory + b"".join(images))
    path.with_name(BADGE_PATH.name).write_bytes(_png(96))
    return path


if __name__ == "__main__":
    print(build_icon())
