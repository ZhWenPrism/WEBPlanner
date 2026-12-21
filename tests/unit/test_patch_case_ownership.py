import numpy as np

from webplanner.data.dataset import PatchDataset


def test_callers_cannot_change_loaded_cases_or_foreground_locations():
    image = np.arange(64, dtype=np.float32).reshape(4, 4, 4)
    labels = np.zeros(image.shape, dtype=np.uint8)
    labels[1:3, 1:3, 1:3] = 1
    dataset = PatchDataset([(image, labels)], patch_size=4, foreground_oversample=1)
    expected = dataset.sample(0)
    image[:] = -100
    labels[:] = 2
    for actual, original in zip(dataset.sample(0), expected):
        np.testing.assert_array_equal(actual, original)
    assert set(dataset.locations[0]) == {1}


def test_in_place_normalization_does_not_change_input_or_other_cases():
    image = np.ones((4, 4, 4), dtype=np.float32)
    labels = np.zeros(image.shape, dtype=np.uint8)

    def normalize(values):
        values += 2
        return values

    dataset = PatchDataset([(image, labels), (image, labels)], patch_size=4, normalize=normalize)
    np.testing.assert_array_equal(image, 1)
    for index in (0, 1):
        np.testing.assert_array_equal(dataset.sample(index)[0], 3)


def test_normalization_results_are_owned_even_if_callback_reuses_a_buffer():
    buffer = np.ones((4, 4, 4), dtype=np.float32)
    dataset = PatchDataset([(np.zeros_like(buffer), np.zeros_like(buffer))],
                           patch_size=4, normalize=lambda _: buffer)
    buffer[:] = 5
    np.testing.assert_array_equal(dataset.sample(0)[0], 1)
