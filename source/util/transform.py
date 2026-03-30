import numpy as np
import torch
                          
                                                        
                                                  
                                                       
                                                             
class Compose(object):
                                                                                   
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, data, label):
        for t in self.transforms:
            data, label = t(data, label)
        return data, label


class ToTensor(object):
                                                     
    def __call__(self, data, label):
                                             
        data = torch.from_numpy(data).float()
        label = torch.from_numpy(label).long()
        return data, label


                                                                              
def _backup_norm_xyz(data: np.ndarray):
                                                     
    return data[:, 6:9].copy() if data.shape[1] >= 9 else None

def _restore_norm_xyz(data: np.ndarray, backup):
                              
    if backup is not None:
        data[:, 6:9] = backup

def _xyz_slice():
    return slice(0, 3)

def _rgb_slice(data: np.ndarray):
    return slice(3, 6) if data.shape[1] >= 6 else None


def _has_normals(data: np.ndarray) -> bool:
    return isinstance(data, np.ndarray) and data.ndim == 2 and data.shape[1] >= 6


def _rotate_normals(data: np.ndarray, R: np.ndarray):
    if _has_normals(data):
        data[:, 3:6] = data[:, 3:6] @ R.T


def _rescale_normals_anisotropic(data: np.ndarray, scales: np.ndarray):
    if not _has_normals(data):
        return
    inv_scale = (1.0 / scales).astype(np.float32)
    normals = data[:, 3:6] * inv_scale.reshape(1, 3)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    data[:, 3:6] = normals / norms


                                                                     
class RandomRotate(object):
\
\
\
\
       
    def __init__(self, rotate_angle=None, along_z=True):
        self.rotate_angle = rotate_angle
        self.along_z = along_z

    def __call__(self, data, label):
        norm_bak = _backup_norm_xyz(data)
        xyz = _xyz_slice()

        if self.rotate_angle is None:
            angle = np.random.uniform(0.0, 2*np.pi)
        else:
            angle = float(self.rotate_angle)

        if self.along_z:
            c, s = np.cos(angle), np.sin(angle)
            R = np.array([[ c, -s, 0],
                          [ s,  c, 0],
                          [ 0,  0, 1]], dtype=np.float32)
        else:
                                                 
            c, s = np.cos(angle), np.sin(angle)
            R = np.array([[ c, 0,  s],
                          [ 0, 1,  0],
                          [-s, 0,  c]], dtype=np.float32)

        data[:, xyz] = data[:, xyz] @ R.T           
        _rotate_normals(data, R)
        _restore_norm_xyz(data, norm_bak)
        return data, label


class RandomRotatePerturbation(object):
\
\
\
       
    def __init__(self, angle_sigma=0.06, angle_clip=0.18, axes=('z',)):
        self.angle_sigma = angle_sigma
        self.angle_clip = angle_clip
        self.axes = axes                                 

    def __call__(self, data, label):
        norm_bak = _backup_norm_xyz(data)
        xyz = _xyz_slice()

        R = np.eye(3, dtype=np.float32)
        for ax in self.axes:
            ang = np.clip(self.angle_sigma*np.random.randn(), -self.angle_clip, self.angle_clip)
            c, s = np.cos(ang), np.sin(ang)
            if ax == 'x':
                Rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)
                R = Rx @ R
            elif ax == 'y':
                Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
                R = Ry @ R
            elif ax == 'z':
                Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
                R = Rz @ R

        data[:, xyz] = data[:, xyz] @ R.T
        _rotate_normals(data, R)
        _restore_norm_xyz(data, norm_bak)
        return data, label


class RandomScale(object):
\
\
       
    def __init__(self, scale_low=0.7, scale_high=1.5):
        assert scale_low > 0 and scale_high > 0 and scale_high >= scale_low
        self.scale_low = scale_low
        self.scale_high = scale_high

    def __call__(self, data, label):
        norm_bak = _backup_norm_xyz(data)
        s = np.random.uniform(self.scale_low, self.scale_high)
        data[:, 0:3] *= s
        _restore_norm_xyz(data, norm_bak)
        return data, label


class RandomAnisotropicScale(object):
                                  

    def __init__(self, scale_low=0.8, scale_high=1.2):
        assert scale_low > 0 and scale_high > 0 and scale_high >= scale_low
        self.scale_low = float(scale_low)
        self.scale_high = float(scale_high)
        self.last_scales = None

    def __call__(self, data, label):
        norm_bak = _backup_norm_xyz(data)
        scales = np.random.uniform(self.scale_low, self.scale_high, size=3).astype(np.float32)
        data[:, 0:3] *= scales.reshape(1, 3)
        _rescale_normals_anisotropic(data, scales)
        self.last_scales = scales
        _restore_norm_xyz(data, norm_bak)
        return data, label


class RandomHeightScale(object):
\
\
       
    def __init__(self, scale_low=0.95, scale_high=1.05):
        self.scale_low = scale_low
        self.scale_high = scale_high

    def __call__(self, data, label):
        norm_bak = _backup_norm_xyz(data)
        s = np.random.uniform(self.scale_low, self.scale_high)
        data[:, 2] *= s
        _restore_norm_xyz(data, norm_bak)
        return data, label


class RandomShift(object):
\
\
\
       
    def __init__(self, shift_range=0.0):
        self.shift_range = shift_range

    def __call__(self, data, label):
        if self.shift_range <= 0:
            return data, label
        norm_bak = _backup_norm_xyz(data)
        shift = np.random.uniform(-self.shift_range, self.shift_range, 3).astype(np.float32)
        data[:, 0:3] += shift
        _restore_norm_xyz(data, norm_bak)
        return data, label


class RandomJitter(object):
\
\
       
    def __init__(self, sigma=0.005, clip=0.02):
        self.sigma = sigma
        self.clip = clip

    def __call__(self, data, label):
        assert self.clip > 0
        norm_bak = _backup_norm_xyz(data)
        jitter = np.clip(self.sigma * np.random.randn(data.shape[0], 3), -self.clip, self.clip).astype(np.float32)
        data[:, 0:3] += jitter
        _restore_norm_xyz(data, norm_bak)
        return data, label


                                                                     
class ColorDrop(object):
                                     
    def __init__(self, p=0.2):
        self.p = p

    def __call__(self, data, label):
        rgb_slice = _rgb_slice(data)
        if rgb_slice is not None and np.random.rand() < self.p:
            data[:, rgb_slice] = 0.0
        return data, label


class ColorJitter(object):
\
\
\
\
\
       
    def __init__(self, brightness=0.1, contrast=0.1, noise_sigma=0.02):
        self.b = float(brightness)
        self.c = float(contrast)
        self.noise_sigma = float(noise_sigma)

    def __call__(self, data, label):
        rgb_slice = _rgb_slice(data)
        if rgb_slice is None:
            return data, label

        rgb = data[:, rgb_slice].astype(np.float32)

            
        if self.b > 0:
            bf = np.random.uniform(1.0 - self.b, 1.0 + self.b)
            rgb *= bf

                           
        if self.c > 0:
            m = rgb.mean(axis=1, keepdims=True)
            cf = np.random.uniform(1.0 - self.c, 1.0 + self.c)
            rgb = (rgb - m) * cf + m

            
        if self.noise_sigma > 0:
            rgb += self.noise_sigma * np.random.randn(*rgb.shape).astype(np.float32)

        data[:, rgb_slice] = np.clip(rgb, 0.0, 1.0)
        return data, label
