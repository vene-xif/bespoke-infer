# Evict the n-gram table from the page cache (posix_fadvise DONTNEED): the next prompt reads its rows from NVMe, as a
# fresh prompt does in serving.
import os, glob
for f in glob.glob("/mnt/barbara/bespoke/models/flash-next-ngram-pk12/*.bin"):
    fd = os.open(f, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
