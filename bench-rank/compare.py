"""Compare builds of scipy.ndimage._nd_image: compare.py OLD NEW ALWAYS_NEW [SECONDS]

OLD is main, NEW is the branch, and ALWAYS_NEW is the branch without the rule
which keeps the old code for tiny footprints.  Every argument is a directory.
"""
import glob, importlib.util, os, sys, time
import numpy as np
import scipy.ndimage as nd

def load(directory):
    [path] = glob.glob(os.path.join(directory, '_nd_image*'))
    spec = importlib.util.spec_from_file_location('_nd_image', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, os.path.getsize(path)

(old, old_size), (new, new_size), (always, _) = map(load, sys.argv[1:4])
seconds = float(sys.argv[4]) if len(sys.argv) > 4 else 60
print(f'size of the module: {old_size} -> {new_size} bytes\n')

def times(modules, image, footprint, min_time=.04):
    out = np.empty_like(image)
    n = int(footprint.sum())
    best = [np.inf] * len(modules)
    start = time.perf_counter()
    while time.perf_counter() - start < min_time or np.inf in best:
        for i, module in enumerate(modules):
            t = time.perf_counter()
            module.rank_filter(image, n // 2, footprint, out, 2, 0., [0] * image.ndim)
            best[i] = min(best[i], time.perf_counter() - t)
    return [t / image.size * 1e9 for t in best]

rng = np.random.default_rng(0)

def images(shape):
    noise = rng.normal(size=shape)
    smooth = nd.gaussian_filter(rng.normal(size=shape), 4)
    smooth /= smooth.std()
    return {'noisy float32': (smooth + noise).astype('f4'), 'noisy float64': smooth + noise,
            'smooth float32': smooth.astype('f4'), 'photo uint8': (smooth * 40 + noise * 5 + 128).clip(0, 255).astype('u1'),
            'mask uint8': (smooth > 0).astype('u1'), 'constant uint8': np.zeros(shape, 'u1')}

n = 256
flat, solid = images((n, n)), images((40,) * 3)
print('ns per pixel, old -> new')
print('| window | uint8 | float32 | float64 |\n|---|---|---|---|')
for k in 3, 5, 7, 11, 15, 21, 31, 41:
    cells = []
    for kind in 'photo uint8', 'noisy float32', 'noisy float64':
        a, b = times((old, new), flat[kind], np.ones((k, k), bool))
        cells.append(f'{a:.0f} -> {b:.0f} ({a/b:.1f}x)')
    print(f'| {k}x{k} |', ' | '.join(cells), '|', flush=True)

def table(title, windows, module):
    print(f'\n{title}\n| window |', ' | '.join(flat), '|\n|---' * 1 + '|---' * len(flat) + '|')
    for name, footprint in windows:
        cells = []
        for image in (flat if footprint.ndim == 2 else solid).values():
            a, b = times((old, module), image, footprint, .025)
            cells.append(f'{a/b:.2f}x')
        print(f'| {name} |', ' | '.join(cells), '|', flush=True)

sizes = [(1, 5), (2, 3), (1, 7), (2, 4), (3, 3), (1, 9), (9, 1), (2, 5), (5, 2), (1, 11), (11, 1), (3, 4), (4, 3), (1, 13), (13, 1),
         (3, 5), (4, 4), (5, 5), (2, 2, 2), (1, 3, 3), (2, 2, 3), (2, 3, 3), (3, 3, 3)]
sizes = [(f'{np.prod(s)}: {s}', np.ones(s, bool)) for s in sizes]
table('always the new code, times faster than the old code', sizes, always)

def sparse(shape, count):
    f = np.zeros(shape, bool)
    f.ravel()[rng.choice(f.size, count, replace=False)] = True
    return f

y, x = np.mgrid[-15:16, -15:16]
grid = np.zeros((41, 41), bool)
grid[::4, ::4] = True
shapes = sizes[4:7] + sizes[-3:] + [
    ('disk, radius 15', x**2 + y**2 <= 225), ('ring, radius 15', (x**2 + y**2 <= 225) & (x**2 + y**2 >= 169)),
    ('1 of 16 in 41x41', grid), ('20 in 61x61', sparse((61, 61), 20)), ('300 in 61x61', sparse((61, 61), 300))]
table('the branch, times faster than the old code', shapes, new)

# random comparisons
types = '? u1 u2 u4 i1 i2 i4 f4 f8 l L q Q'.split()
end = time.time() + seconds
cases = different = large = 0
while time.time() < end:
    ndim = int(rng.choice([1, 2, 2, 2, 3, 3, 4]))
    shape = tuple(rng.integers(1, {1: 60, 2: 26, 3: 10, 4: 6}[ndim], ndim).tolist())
    if rng.random() < .01:  # the output is computed in several tiles
        shape = {1: (40000,), 2: (250, 160), 3: (30, 40, 30), 4: (13, 14, 15, 16)}[ndim]
        shape = tuple(int(n * rng.uniform(.6, 1.3)) for n in rng.permutation(shape))
        large += 1
    size = tuple(rng.integers(1, {1: 40, 2: 12, 3: 6, 4: 4}[ndim], ndim).tolist())
    footprint = np.ones(size, bool) if rng.random() < .5 else rng.random(size) < rng.random()
    count = int(footprint.sum())
    origin = [int(rng.integers(-(k // 2), k - k // 2)) if rng.random() < .3 else 0 for k in size]
    mode = int(rng.integers(0, 5))
    if count == 0 or mode == 2 and any(max(k // 2 + o, k - 1 - k // 2 - o) >= 4 * l for k, o, l in zip(size, origin, shape)):
        continue  # the old code reads outside of the array, see gh-27351
    t = str(rng.choice(types))
    unsigned = t in '?u1u2u4LQ'
    low, high = (0, 2) if t == '?' else (0, 200) if unsigned else (-100, 100)
    image = (rng.integers(low, high, shape) if rng.random() < .5 else np.full(shape, 1) if rng.random() < .1
             else rng.random(shape) * (high - low) + low).astype(t)
    out_type = t if rng.random() < .6 else str(rng.choice(types))
    if out_type in '?u1u2u4LQ' and not unsigned:
        image = np.abs(image)
    if rng.random() < .3:
        image = image[(slice(None, None, -1),) * ndim]
    cval = float(rng.choice([0, 1, 7, 2.5] if unsigned or out_type in '?u1u2u4LQ' else [0, -3, 7, 2.5]))
    rank = int(rng.integers(0, count))
    results = []
    for module in old, new, always:
        results.append(np.zeros(shape, out_type))
        module.rank_filter(image, rank, footprint, results[-1], mode, cval, origin)
    cases += 1
    if not (np.array_equal(results[0], results[1]) and np.array_equal(results[0], results[2])):
        different += 1
        if different < 5:
            print('DIFFERENT', shape, size, t, out_type, mode, cval, rank, origin)
print(f'\n{cases} random comparisons with the old code ({large} large images), different: {different}')
sys.exit(different > 0)
