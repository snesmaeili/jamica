Resolved `chunk_size="auto"` after whitened data are placed on their target
device, using `data_white`'s actual device placement (`array_is_on_gpu`) and
concrete GPU device for `memory_stats()` queries rather than inferring the
device from JAX's global default backend. CPU-placed fits on GPU hosts now use
CPU cache blocking and system-RAM sizing, and multi-GPU fits query the VRAM
budget of the specific GPU holding the data.
