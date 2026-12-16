#!/usr/bin/env python3
"""
PCD v0.7 二进制格式读写（支持任意 FIELDS / TYPE / SIZE / COUNT 组合）
用于 FAST-LIO2 输出的点云地图文件。
"""
import numpy as np
from pathlib import Path

_TYPE_MAP = {'F': np.float32, 'I': np.int32, 'U': np.uint32}


def _build_dtype(fields, types, sizes, counts):
    """由 PCD header 构建 numpy structured dtype。"""
    fmt = []
    for f, t, s, c in zip(fields, types, sizes, counts):
        base = _TYPE_MAP[t]
        if c > 1:
            fmt.append((f, (base, c)))
        else:
            fmt.append((f, base))
    return np.dtype(fmt)


def read_pcd(path):
    """
    读取 PCD 文件，返回 (points_array, header_info)。
    points_array 为 structured numpy array（行数 = 点数）。
    header_info 为 dict，包含 header 各行原始内容与 FIELDS 等元信息。
    """
    path = Path(path)
    header_lines = []
    with open(path, 'rb') as f:
        # 读取 header 直到 DATA 行
        line = f.readline()
        while line and not line.lstrip().startswith(b'DATA'):
            header_lines.append(line.rstrip(b'\n'))
            line = f.readline()
        data_line = line

        fields = types = sizes = counts = None
        points = None
        for hl in header_lines:
            parts = hl.decode().split()
            if not parts:
                continue
            key, val = parts[0], parts[1:]
            if key == 'FIELDS':
                fields = val
            elif key == 'TYPE':
                types = val
            elif key == 'SIZE':
                sizes = [int(v) for v in val]
            elif key == 'COUNT':
                counts = [int(v) for v in val]
            elif key == 'POINTS':
                points = int(val[0])

        assert fields and types and sizes and counts and points is not None, \
            'PCD header 字段不完整'

        data_format = data_line.decode().strip()
        if 'binary' not in data_format:
            raise NotImplementedError('仅支持 binary 格式 PCD')

        dtype = _build_dtype(fields, types, sizes, counts)
        # 二进制数据从 DATA 行之后开始
        nbytes = points * dtype.itemsize
        raw = f.read(nbytes)
        arr = np.frombuffer(raw, dtype=dtype, count=points)

    header_info = {
        'header': '\n'.join(h.decode() for h in header_lines) + '\n' +
                  data_line.decode().rstrip('\n'),
        'fields': fields,
        'types': types,
        'sizes': sizes,
        'counts': counts,
        'points': points,
        'data_format': data_format,
    }
    return arr, header_info


def write_pcd(path, points, header_info=None):
    """
    写 PCD binary 文件。points 为 structured numpy array。
    若提供 header_info 则复用原 header 元信息（字段结构需一致）。
    """
    path = Path(path)
    n = len(points)

    if header_info is not None and header_info['fields']:
        fields = header_info['fields']
        types = header_info['types']
        sizes = header_info['sizes']
        counts = header_info['counts']
    else:
        # 从 dtype 推断
        fields, types, sizes, counts = [], [], [], []
        for name, dt in points.dtype.fields.items():
            base, sub = dt[0], dt[1]
            if sub is not None and base.subdtype is not None:
                b, shape = base.subdtype
                fields.append(name)
                types.append('F' if b == np.float32 else 'I')
                sizes.append(b.itemsize)
                counts.append(int(np.prod(shape)))
            else:
                fields.append(name)
                if base == np.float32:
                    types.append('F')
                elif base in (np.int32,):
                    types.append('I')
                elif base == np.uint32:
                    types.append('U')
                else:
                    raise ValueError(f'不支持的类型: {base}')
                sizes.append(base.itemsize)
                counts.append(1)

    header = (f'# .PCD v0.7 - Point Cloud Data file format\n'
              f'VERSION 0.7\n'
              f'FIELDS {" ".join(fields)}\n'
              f'SIZE {" ".join(map(str, sizes))}\n'
              f'TYPE {" ".join(types)}\n'
              f'COUNT {" ".join(map(str, counts))}\n'
              f'WIDTH {n}\n'
              f'HEIGHT 1\n'
              f'VIEWPOINT 0 0 0 1 0 0 0\n'
              f'POINTS {n}\n'
              f'DATA binary\n')

    with open(path, 'wb') as f:
        f.write(header.encode())
        f.write(points.tobytes())
    return n


def points_xyz(points):
    """从 structured array 提取 (N,3) float32 xyz。"""
    return np.column_stack([points['x'], points['y'], points['z']]).astype(np.float32)


if __name__ == '__main__':
    import sys
    arr, info = read_pcd(sys.argv[1])
    xyz = points_xyz(arr)
    print(f"points={len(arr)} fields={info['fields']} "
          f"xyz_range=min{xyz.min(0)} max{xyz.max(0)}")
