from water_column_sonar_resampling import water_column_resampling
import numpy as np
import xarray as xr


def test_open(tmp_path):
    # A small store to ensure the testing suite doesn't take too long
    dt_array = xr.DataArray(
        data=np.empty((1024, 1024), dtype='int8'),
        dims=('depth', 'time')
    )

    dt_array = dt_array.chunk({'time': 1024, 'depth': 1024})

    # Adding it to a local store
    local_store = xr.Dataset(data_vars={'Sv': dt_array})

    temp_store = f'{tmp_path}/TMP_STORE.zarr'

    # Writing the local store to a temporary zarr file
    local_store.to_zarr(temp_store, mode='w', compute=True, zarr_format=2)
    
    # Opening it and running tests
    x = water_column_resampling.WaterColumnResample(temp_store, 1)
    x.open_store()
    assert x.get_dimension() is not None

def test_resampled_tree(tmp_path):
    depth = np.arange(10)
    time = np.arange(16)
    freq = np.array([18])

    # Make synthetic data deterministic for testing
    np.random.seed(0)
    ds = np.random.randint(-70, -20, size=(len(freq), len(depth), len(time)))
    bottom = np.array([1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9])

    level_0 = xr.Dataset(
        {
            'Sv': (('frequency', 'depth', 'time'), ds),
            'bottom': (('time',), bottom)
        },

        coords= {
            'frequency': freq,
            'depth': depth,
            'time': time
        }
    )

    temp_store = tmp_path/'TMP_STORE.zarr'

    level_0.to_zarr(temp_store, mode='w', zarr_format=3)

    # Opening it and running tests
    x = water_column_resampling.WaterColumnResample(temp_store, 1)
    x.zoom_levels = 2  # Manually setting zoom levels for testing
    tree = x.resample_tree()

    level_0 = tree['level_0'].dataset
    level_1 = tree['level_1'].dataset
    level_2 = tree['level_2'].dataset

    assert 'level_0' in tree
    assert 'level_1' in tree
    assert "level_2" in tree

    assert level_1.sizes['time'] == level_0.sizes['time'] // 2 # Checks to make sure the time dimension halved
    assert level_1.sizes['depth'] == level_0.sizes['depth'] # But also checks to make sure depth dimension is untouched

def test_new_array(tmp_path):
    depth = np.arange(0, 4)
    time = np.arange(0, 6)
    freq = np.array([18])

    # Make synthetic data deterministic for testing
    np.random.seed(0)
    sv_data = np.random.randint(-70, -20, size=(len(freq), len(depth), len(time))).astype(np.float32)
    bottom = np.array([1, 2, 2, 3, 3, 4])
    
    dt_array = xr.Dataset(
        {
            'Sv': (('frequency', 'depth', 'time'), sv_data),
            'bottom': (('time',), bottom)
        },

        coords= {
            'frequency': freq,
            'depth': depth,
            'time': time
        }
    )

    dt_array = dt_array.chunk({'frequency': 1, 'time': 2, 'depth': 2})

    temp_store = tmp_path/'TMP_STORE.zarr'

    dt_array.to_zarr(temp_store, mode='w', compute=True, zarr_format=2)

    # Opening it and running tests
    x = water_column_resampling.WaterColumnResample(temp_store, 1)
    local_store = x.new_dataarray()

    assert isinstance(local_store, xr.Dataset) # Ensures the store is an xarray Dataset
    assert 'Sv' in local_store
    assert local_store['Sv'].dtype == np.int8

    # Build expected array from the original sv_data (frequency, depth, time)
    expected = sv_data[0].copy()
    for t_idx in range(expected.shape[1]):
        mask = np.arange(expected.shape[0]) >= bottom[t_idx]
        expected[mask, t_idx] = 0.0

    expected = expected.astype(np.int8)

    stored = local_store['Sv'][:]

    # Ensure shapes match and values are equal after masking and casting
    assert stored.shape == expected.shape
    assert np.array_equal(stored, expected)

def test_dtype(tmp_path):
    depth = np.arange(0, 4)
    time = np.arange(0, 8)
    freq = np.array([18])

    # Make synthetic data deterministic for testing
    np.random.seed(0)
    sv_data = np.random.randint(-70, -20, size=(len(freq), len(depth), len(time))).astype(np.float32)
    bottom = np.array([1, 2, 2, 3, 3, 4, 3, 4])
    
    dt_array = xr.Dataset(
        {
            'Sv': (('frequency', 'depth', 'time'), sv_data),
            'bottom': (('time',), bottom)
        },

        coords= {
            'frequency': freq,
            'depth': depth,
            'time': time
        }
    )

    dt_array = dt_array.chunk({'frequency': 1, 'time': 2, 'depth': 2})

    temp_store = tmp_path/'TMP_STORE.zarr'

    dt_array.to_zarr(temp_store, mode='w', compute=True, zarr_format=2)

    # Opening it and running tests
    x = water_column_resampling.WaterColumnResample(str(temp_store), 1)
    x.zoom_levels = 3
    tree = x.resample_tree()

    for level in range(0, x.zoom_levels):
        level_name = f'level_{level}'
        ds = tree[level_name].dataset

        assert ds['Sv'].dtype == np.int8