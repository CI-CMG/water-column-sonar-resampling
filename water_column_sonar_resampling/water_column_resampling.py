import xarray as xr
import s3fs
import numpy as np
import tqdm

# Can change method name later on
class WaterColumnResample:
    def __init__(self, store_link, fraction):
        """
        Arguments:
            store_link (str): The link to the zarr store (can be local or s3)
            fraction (float): The fraction of the time dimension to use for testing (between 0 and 1)
        """
        self.store_link = store_link
        self.file_system = s3fs.S3FileSystem(anon=True)
        self.store = None
        self.data_set = None
        self.attributes = None
        self.zoom_levels = None
        self.fraction = fraction # This is strictly for testing purposes as it will slice the time dimension to x% of the original

    # Actually opens the zarr store based on the link given
    def open_store(self):
        if "s3://" in str(self.store_link):
            self.data_set = xr.open_dataset(
                self.store_link, 
                engine='zarr',
                chunks='auto',
                storage_options={'anon': True}
                )
        else:
            self.data_set = xr.open_dataset(
                self.store_link, 
                engine='zarr', 
                chunks='auto'
                )

        # The aformentioned fraction slicing for testing purposes    
        if self.fraction < 1.0:
            max_index = int(len(self.data_set.time) * self.fraction)
            self.data_set = self.data_set.isel(time=slice(0, max_index))
    
    # Returns the default dimensions of the data set, or the dimensions of a specified variable
    def get_dimension(self, dimension=None):
        """
        Args:
            dimension (str): The dimension to get the size of (width, time, frequency). If None, returns all dimensions.
        """
        self.open_store()
        ds = self.data_set

        if dimension in ds.dims:
            return ds.sizes[dimension]
            
        else:
            return "Error: Dimension not found in dataset."

    # Given the time dimension, determines the number of zoom levels    
    def determine_zoom_levels(self):
        time_dim = self.get_dimension('time')
        zoom_levels = 0

        while time_dim >= 4096: # Can define some kind of acceptable range later
            time_dim = time_dim // 2
            zoom_levels += 1

        self.zoom_levels = zoom_levels

    # Makes an empty datatree and writes it to the disk
    def make_tree(self):
        # Initializing an empty data tree
        empty_tree = xr.DataTree()

        # The empty tree is written to the disk
        # empty_tree.to_zarr("empty_tree.zarr", mode='w') # TODO: temporarily waiting to write this

        return empty_tree

    def resample_tree(self):
        if self.zoom_levels is None:
            self.determine_zoom_levels()

        tree = self.make_tree() # TODO: get size and pass in

        # Establishing level 0 before the loop
        level_0 = self.new_dataarray()
        tree['level_0'] = xr.DataTree(dataset= level_0, name='level_0')
        tree['level_0'].to_zarr('empty_tree.zarr', mode='w', zarr_format=3)

        last_ds = level_0

        # TODO: Process this in chunks similar to the approach new_dataarray() takes-- it will lower the memory footprint
        for level in range(1, self.zoom_levels + 1):
            print(f'level: {level}')

            # Uses the coarsen method to downsample by a factor of 2 along the time dimension
            resampled_data = last_ds.coarsen(time=2, boundary='trim').mean()

            print(f"previous shape: {last_ds['Sv'].shape}")
            print(f" current shape: {resampled_data['Sv'].shape}")

            # Recast into int8
            resampled_data = resampled_data.astype('int8')

            # Assigns the resampled data to the appropriate level in the tree
            tree[f'level_{level}'] = xr.DataTree(dataset=resampled_data, name=f'level_{level}')

            # Updates last_ds for the next iteration
            last_ds = resampled_data

        # Writes the completed tree to disk
        tree.to_zarr('empty_tree.zarr', mode='w') # TODO: problem here

        return tree

    # Creates a new dataarray with just depth and time   
    def new_dataarray(self):
        # This opens the store from the cloud servers
        self.open_store()
        cloud_store = self.data_set
        masked_store = cloud_store.Sv.where(cloud_store.depth < cloud_store.bottom)

        # Pulling specific data from the cloud store
        depth = masked_store['depth'].values
        time = masked_store['time'].values

        # Initializing the local data array
        dt_array = xr.DataArray(
            data=np.empty((len(depth), len(time)), dtype='int8'),
            dims=('depth', 'time')
        )

        dt_array = dt_array.chunk({'time': 1024, 'depth': 1024})

        # Initializing the local store with the data array in it
        local_store = xr.Dataset(
            data_vars={
                'Sv': dt_array
            }
        )
        
        # Copies the data in 1024 chunks across the time axis (for loops)
        depth_chunk = 1024
        time_chunk = 1024
        for time_start in tqdm.tqdm(range(0, len(time), time_chunk), desc="Processing time chunks"):
            time_end = min(time_start + time_chunk, len(time))
            for depth_start in tqdm.tqdm(range(0, len(depth), depth_chunk), desc="Processing depth chunks", leave=False):
                depth_end = min(depth_start + depth_chunk, len(depth))
                
                # Extract the chunk from the masked_store
                chunk = masked_store.isel(depth=slice(depth_start, depth_end), time=slice(time_start, time_end), frequency=0)

                # Add/Replace all needed zeros
                chunk_clean = np.nan_to_num(chunk.values, nan=0.0, posinf=0.0, neginf=0.0)

                # Recast
                chunk_clean = chunk_clean.astype('int8')
                
                # Assign the chunked data to the corresponding location in the local_store
                local_store['Sv'][depth_start:depth_end, time_start:time_end] = chunk_clean

        return local_store