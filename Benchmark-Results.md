# Reproducing Benchmark Results
This document refers to our research paper "DynaSOAr: A Parallel Memory Allocator for Object-oriented Programming on GPUs with Efficient Memory Access".

## Overall Benchmark Running Time
If no problem size/heap size is specified, the build scripts compile our benchmark applications with the default sizes which were used when creating the benchmarks in our paper. Different GPUs have different performance characteristics, but the ratios between the running times with different allocators should be similar to the ones reported in the paper.

```bash
$ build_scripts/build_nbody.sh
$ bin/nbody_dynasoar
62208209, 327237         # 62 seconds

$ bin/nbody_baseline_aos
184639539                # 184 seconds

$ bin/nbody_baseline_soa
87614381                 # 84 seconds

$ build_scripts/build_nbody.sh -a mallocmc
$ bin/nbody_dynasoar
162730113, 187784        # 162 seconds

$ build_scripts/build_nbody.sh -a halloc
$ bin/nbody_dynasoar
181976756, 185857        # 181 seconds

$ build_scripts/build_nbody.sh -a bitmap
$ bin/nbody_dynasoar
149374736, 503076        # 149 seconds

$ build_scripts/build_nbody.sh -a cuda
$ bin/nbody_dynasoar
194476443, 190327        # 194 seconds
```

The following image shows the overall running time of all benchmarks (Figure 10 in the paper). The running times of `nbody` above are very close to the numbers reported in the paper. E.g., the red bar is somewhere around 62 seconds. We have benchmark scripts for all applications, so readers should be able to reproduce our results for all applications.

![Benchmark Running Time](images/paper_bench.png)


## Space Efficiency
Our numbers for space efficiency (Figure 11) require a bit more time to reproduce. Basically, we have to run the same problem size with smaller and smaller heap sizes until the program crashes, to determine how much memory an allocator needs. This process can be automated with shell scripts, but they will run for multiple hours.

Here is an example for `wa-tor`. First, we determine the minimum heap size when using DynaSOAr. We compile the program in debug mode and try heap sizes `17*64*64*64` and `16*64*64*64`. (We could find these heap sizes with a binary search.) We can see that the benchmark finishes successfully with the first heap size but crashes with the second one. This means that the minimum heap size is somewhere in-between.

```bash
$ build_scripts/build_wa_tor.sh -d -m "17*64*64*64"
$ bin/wator_dynasoar_no_cell
(lots of output, but runs through without crash)

$ build_scripts/build_wa_tor.sh -d -m "16*64*64*64"
$ bin/wator_dynasoar_no_cell
(...)
./bitmap/bitmap.h:171: SizeT Bitmap<SizeT, N, ContainerT, ScanType>::deallocate_seed(int) [with SizeT = int, N = 65536, ContainerT = unsigned long long, ScanType = 1]: block: [1769,0,0], thread: [253,0,0] Assertion `success` failed.
GPUassert: device-side assert triggered ./allocator/soa_executor.h 135
```

We assume from now that the minimum heap size for `wa-tor` is `17*64*64*64`. (It is in fact a bit lower, which penalizes DynaSOAr a little bit, but that's OK.) From the debug output we can see that DynaSOAr's heap size is `261 MiB = 273887391 bytes` with this configuration.


```
┌───────────────────────────────────────────────────────────────────────┐
│ Smallest block type:                                            4Fish │
│ Max. #objects:            4456448                                     │
│ Block size:                  3904 bytes                               │
│ #Blocks:                    69632                                     │
│ #Bitmap levels:                 3                                     │
│ Data buffer size:     000259.250000 MB                                │
│ Allocator overead:    000001.949371 MB + block overhead               │
│ Total memory usage:   000261.199371 MB                                │
└───────────────────────────────────────────────────────────────────────┘
```

Now let's build the benchmark with mallocMC and give the allocator `273887391` bytes. We see in Figure 11 that the maximum problem size with mallocMC is somewhere between 20% and 40% of the maximum problem size with DynaSOAr (given the same amount of heap memory). So let's try to run the program with a 40% problem size by modifying the size in Y direction. Note that this benchmark has two size parameters (`-x` and `-y`). The default y value is `2560`, so let's try with `0.4 * 2560 = 1024`. As we see, the allocator runs out of memory and the program crashes.

```bash
$ build_scripts/build_wa_tor.sh -d -m "17*64*64*64" -s 273887391 -y 1024 -a mallocmc
$ bin/nbody_dynasoar_no_cell
(...)
example/configuration/mallocmc/allocator_config.h:36: T *AllocatorState<AllocatorT>::allocate_new() [with T = Fish, AllocatorT = SoaAllocatorAdapter<AllocatorState, 4456448U, Agent, Fish, Shark>]: block: [1588,0,0], thread: [157,0,0] Assertion `ptr != nullptr` failed.
GPUassert: device-side assert triggered example/configuration/mallocmc/../allocator_interface_adapter.h 270
```

Now let's try with a 20% problem size, i.e., `y = 512`. This time, the program runs through successfully.
```bash
$ build_scripts/build_wa_tor.sh -d -m "17*64*64*64" -s 273887391 -y 512 -a mallocmc
$ bin/nbody_dynasoar_no_cell
(...)
13004013, 10276546
```

We can see from this experiment that the maximum problem size of `wa-tor` with mallocMC is somewhere between 20% and 40% of the maximum problem size of `wa-tor` with DynaSOAr. This is consistent with the ~35% reported in Figure 11 in the paper.

![Benchmark Running Time](images/paper_problem_size.png)



