from types import SimpleNamespace as NS
import numpy as np


def stack_slice(z, value=1, **changes):
    values = dict(ImageOrientationPatient=[1, 0, 0, 0, 1, 0],
                  ImagePositionPatient=[10, 20, z], PixelSpacing=[.7, .4],
                  SliceThickness=1., Rows=2, Columns=2, SamplesPerPixel=1,
                  pixel_array=np.full((2, 2), value, np.uint16))
    values.update(changes)
    return NS(**values)


def enhanced(positions=(2, 0, 1)):
    frames = [NS(PlanePositionSequence=[NS(ImagePositionPatient=[10, 20, z])]) for z in positions]
    shared = NS(PlaneOrientationSequence=[NS(ImageOrientationPatient=[1, 0, 0, 0, 1, 0])],
                PixelMeasuresSequence=[NS(PixelSpacing=[.7, .4], SliceThickness=1.)])
    return NS(NumberOfFrames=len(frames), Rows=2, Columns=2, SamplesPerPixel=1,
              pixel_array=np.broadcast_to(np.arange(1, len(frames) + 1, dtype=np.uint16)[:, None, None],
                                          (len(frames), 2, 2)).copy(),
              SharedFunctionalGroupsSequence=[shared], PerFrameFunctionalGroupsSequence=frames)
