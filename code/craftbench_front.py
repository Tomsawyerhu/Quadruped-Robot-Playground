"""Private FPV evidence. Only the unmodified JPEG is visible to the model."""
from __future__ import annotations
from hashlib import sha256
import json
from math import atan2, degrees, hypot, isclose, isfinite
from pathlib import Path


def _native_range_target(target, target_xy):
    if target.startswith("/CraftBenchExtended/") and target_xy is not None:
        if len(target_xy) != 2 or not all(map(isfinite, target_xy)):
            raise ValueError("Invalid native target range center")
        return list(target_xy)
    return None


def _range_matches_camera(info):
    target_xy = info.get("range_target_xy")
    if target_xy is None:
        return True
    position = info["camera_xyz"]
    return (_native_range_target(info["target_prim"], target_xy) is not None
            and len(position) == 3 and all(map(isfinite, position))
            and isclose(info["distance"], hypot(position[0]-target_xy[0], position[1]-target_xy[1]),
                        rel_tol=1e-12, abs_tol=1e-12))


def capture_frame(camera, stage, target, jpeg, *, target_xy=None, tag_prim=None):
    from pxr import Gf, UsdGeom
    from craftbench_acceptance import instance_mask

    mask = instance_mask(camera, target)
    xf = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(target))
    # In these task assets the detailed face (latch, pocket, sign...) is local -Y.
    center = xf.Transform(Gf.Vec3d(0, 0, 0))
    normal = xf.TransformDir(Gf.Vec3d(0, -1, 0))
    px, py, pz = camera.pos_w[0].tolist()
    range_target_xy = _native_range_target(target, target_xy)
    # Native USD instances can have distant pivots. Measure from the scoring zone center.
    center_xy = center if range_target_xy is None else range_target_xy
    vx, vy = px-center_xy[0], py-center_xy[1]
    angle = degrees(atan2(abs(vx*normal[1]-vy*normal[0]), vx*normal[0]+vy*normal[1]))
    info = {'target_prim':target, 'camera_xyz':[px,py,pz], 'distance':hypot(vx,vy),
            'angle':angle, 'jpeg_sha256':sha256(jpeg).hexdigest(),
            'pixels':int(mask.sum()), 'shape':list(mask.shape)}
    if range_target_xy is not None:
        info["range_target_xy"] = range_target_xy
    if tag_prim is not None:
        info["tag_prim"] = tag_prim
        info["tag_pixels"] = int(instance_mask(camera, tag_prim).sum())
    return info, mask


def save_capture(folder, label, ep, stage, target, scene, *, target_xy=None, tag_prim=None):
    import numpy as np
    jpeg=ep.observe()['camera_jpeg']
    info,mask=capture_frame(ep.env.scene['front_camera'].data,stage,target,jpeg,target_xy=target_xy,
                            tag_prim=tag_prim)
    info.update(scene_sha256=sha256(scene.read_bytes()).hexdigest(),pose=ep.pose())
    (folder/(label+'.jpg')).write_bytes(jpeg)
    np.save(folder/(label+'.npy'),mask,allow_pickle=False)
    (folder/(label+'.json')).write_text(json.dumps(info,indent=2))
    print('FRONT',label,info['angle'],info['pixels'],flush=True)


# Reference images are compatible with v1. Only the scoring contract changes.
PROTOCOL = 'target-pixel-v2'
REFERENCE_FORMATS = {'front-pixel-v1', PROTOCOL}
# Only these two props are surfaces of revolution around Z.
SYMMETRIC = {'/CraftBenchTask/SurveyBeacon', '/CraftBenchTask/ParkBall'}
MIN_COVERAGE = .60
MIN_IOU = .55
MIN_MATCH = .52
SPARSE_FILL_THRESHOLD = .30
DEFAULT_MIN_TAG_PIXELS = 12
SIDE = 64


def _dilate4(mask):
    """1-cell 4-neighbor binary dilation for thin-frame silhouettes (e.g. bicycles)."""
    out = mask.copy()
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


def _canonical(jpeg, mask):
    """Translate and isotropically scale visible pixels on a square sampling grid."""
    import io
    import numpy as np
    from PIL import Image

    with Image.open(io.BytesIO(jpeg)) as pic:
        rgb = np.asarray(pic.convert('RGB'))
    if mask.shape != rgb.shape[:2] or mask.dtype != np.bool_:
        raise ValueError('Frame and instance mask do not agree')
    y, x = np.nonzero(mask)
    if not x.size:
        return None
    x0, y0, x1, y1 = int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)
    scale = max(x1-x0, y1-y0) / (SIDE-4)
    axis = (np.arange(SIDE) + .5 - SIDE/2)*scale
    u = np.floor((x1+x0)/2+axis).astype(int)
    v = np.floor((y1+y0)/2+axis).astype(int)
    roi = np.ix_(v.clip(0, mask.shape[0]-1),u.clip(0, mask.shape[1]-1))
    valid = mask[roi] & ((u>=x0)&(u<x1)) & ((v>=y0)&(v<y1))[:,None]
    rgba = np.zeros((SIDE, SIDE, 4), dtype=np.uint8)
    rgba[valid,:3] = rgb[roi][valid]
    rgba[valid,3] = 1
    return rgba, [x0,y0,x1,y1]


def _decode(ref):
    import base64
    import numpy as np
    import zlib
    pixels = zlib.decompress(base64.b64decode(ref['pixels_z'], validate=True))
    if sha256(pixels).hexdigest() != ref['canonical_sha256']:
        raise ValueError('Damaged target reference')
    return np.frombuffer(pixels, dtype=np.uint8).reshape(SIDE,SIDE,4)


def validate_reference(ref, target):
    if (ref['protocol'] not in REFERENCE_FORMATS or ref['target_prim'] != target or
            not isfinite(ref['angle']) or not 0 <= ref['angle'] <= 180
            or not isfinite(ref['distance']) or ref['distance'] <= 0 or ref['pixels'] < 160 or
            len(ref['scene_sha256']) != 64 or len(ref['jpeg_sha256']) != 64
            or len(ref['canonical_sha256']) != 64 or not ref['pixels_z'] or not _range_matches_camera(ref)):
        raise ValueError('Missing or ineligible front reference')


def read_sample(folder, label, *, target_xy=None):
    import numpy as np
    info=json.loads((folder/(label+'.json')).read_text())
    mask=np.load(folder/(label+'.npy'),allow_pickle=False)
    jpeg=(folder/(label+'.jpg')).read_bytes()
    if (info['jpeg_sha256'] != sha256(jpeg).hexdigest() or info['pixels'] != int(mask.sum())
            or info['shape'] != list(mask.shape)):
        raise ValueError('Unpaired image and mask')
    range_target_xy = _native_range_target(info["target_prim"], target_xy)
    if range_target_xy is not None:
        if "range_target_xy" not in info:
            # Earlier native proofs captured real camera positions with a pivot-relative distance.
            px, py, _ = info["camera_xyz"]
            info.update(range_target_xy=range_target_xy,
                        distance=hypot(px-range_target_xy[0], py-range_target_xy[1]))
        elif info["range_target_xy"] != range_target_xy:
            raise ValueError("Search range center does not match the staged target")
    if not _range_matches_camera(info):
        raise ValueError("Search range does not match the measured camera position")
    return info,mask,jpeg


def make_reference(folder, rule, scene_sha256):
    import base64
    import zlib
    proof=json.loads((folder/'result.json').read_text())
    target_xy = rule["zones"][0]["xy_m"] if rule.get("zones") else None
    meta,mask,jpeg=read_sample(folder,'front',target_xy=target_xy)
    if (not proof['passed'] or proof['contact_pairs'] or not proof['contact_telemetry_ok']
            or meta['scene_sha256'] != scene_sha256 or read_sample(folder,'initial')[0]['pixels']):
        raise ValueError('Unqualified reference capture')
    rgba,box=_canonical(jpeg,mask)
    payload=rgba.tobytes()
    ref=dict(meta,protocol=PROTOCOL,box=box,canonical_sha256=sha256(payload).hexdigest(),
             pixels_z=base64.b64encode(zlib.compress(payload,9)).decode('ascii'))
    validate_reference(ref,rule['target_prim'])
    if not compare(ref,meta,mask,jpeg)['image_ok']:
        raise ValueError('Invalid reference view')
    return ref


REQUIRED_CHECKS = ('size', 'coverage', 'shape')


def compare(ref, info, mask, jpeg, *, min_tag_pixels=None):
    """Compare actual target pixels only. No pixels outside either instance count as matches."""
    import numpy as np
    validate_reference(ref,info['target_prim'])
    if ('scene_sha256' in info and info['scene_sha256'] != ref['scene_sha256']
            or info.get("range_target_xy") != ref.get("range_target_xy") or not _range_matches_camera(info)
            or sha256(jpeg).hexdigest() != info['jpeg_sha256'] or info['pixels'] != int(mask.sum())
            or info['shape'] != list(mask.shape) or info['shape'] != ref['shape']):
        raise ValueError('Mismatched target image, scene, or mask')
    symmetric=info['target_prim'] in SYMMETRIC
    angle=info['angle']
    # Area varies roughly as inverse square of the target range.
    coverage=(info['pixels']/ref['pixels'])*(info['distance']/ref['distance'])**2
    minimum=max(160,round(.30*ref['pixels']))
    # Angle, symmetry, uncut, and appearance are diagnostic only. Score the 3 required checks,
    # plus tag_visible when a tagged search task specifies min_tag_pixels.
    checks={'size': info['pixels'] >= minimum,
            'coverage': coverage >= MIN_COVERAGE, 'uncut':False, 'shape':False, 'appearance':False}
    require_tag = min_tag_pixels is not None and int(min_tag_pixels) > 0
    if require_tag:
        checks['tag_visible'] = int(info.get('tag_pixels', 0)) >= int(min_tag_pixels)
    result={'image_ok':False, 'checks':checks, 'pixels':info['pixels'], 'min_pixels':minimum,
            'angle_deg':angle, 'axially_symmetric':symmetric, 'area_ratio':coverage,
            'mask_iou':0., 'pixel_match':0., 'reference_sha256':ref['jpeg_sha256'],
            'jpeg_sha256':info['jpeg_sha256']}
    if require_tag:
        result.update(tag_pixels=int(info.get('tag_pixels', 0)), min_tag_pixels=int(min_tag_pixels))
    if not info['pixels']:
        return result
    rgba,box=_canonical(jpeg,mask)
    x0,y0,x1,y1=box
    checks['uncut']=x0>0 and y0>0 and x1<mask.shape[1] and y1<mask.shape[0]
    standard=_decode(ref).astype(np.int16)
    a,b=rgba[:,:,3]>0,standard[:,:,3]>0
    shared=a & b
    union=int((a | b).sum())
    # Allow compression noise and a one-cell shift of a detail, never background color.
    matched=np.zeros_like(a)
    for dx,dy in ((0,0),(1,0),(-1,0),(0,1),(0,-1)):
        q=np.roll(standard,(dy,dx),axis=(0,1))
        matched |= shared & (q[:,:,3]>0) & (np.abs(rgba[:,:,:3]-q[:,:,:3]).sum(axis=2) <= 3*52)
    iou,score=int(shared.sum())/union,int(matched.sum())/union
    by, bx = np.nonzero(b)
    ref_fill = int(b.sum()) / max(1, (int(bx.max()) - int(bx.min()) + 1) * (int(by.max()) - int(by.min()) + 1))
    shape_ok = iou >= MIN_IOU
    if ref_fill < SPARSE_FILL_THRESHOLD:
        a_d, b_d = _dilate4(a), _dilate4(b)
        dilated_iou = int((a_d & b_d).sum()) / int((a_d | b_d).sum())
        result["dilated_mask_iou"] = dilated_iou
        shape_ok = shape_ok or (dilated_iou >= MIN_IOU)
    checks.update(shape=shape_ok,appearance=score>=MIN_MATCH)
    req_checks = REQUIRED_CHECKS + (('tag_visible',) if require_tag else ())
    result.update(image_ok=all(checks[k] for k in req_checks),mask_iou=iou,pixel_match=score,box=box)
    return result
