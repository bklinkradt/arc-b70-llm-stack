## Q8_0, both cards (layer split)
Build with Macros:
  GGML_SYCL_DNNL: yes
  GGML_SYCL_F16: yes
  GGML_SYCL_FORCE_MMQ: no
  GGML_SYCL_GRAPH: yes
  GGML_SYCL_SUPPORT_LEVEL_ZERO_API: yes
  GGML_SYCL_SUPPORT_VMM: yes
Running with Environment Variables:
  GGML_SYCL_DEBUG: 0
  GGML_SYCL_DEV_DEBUG: 0
  GGML_SYCL_DEV2DEV_MEMCPY: 0 (SYCL API)
  GGML_SYCL_GET_MEM_API: 0 (Level Zero API)
  GGML_SYCL_ENABLE_DNN: 1
  GGML_SYCL_FA_ONEDNN: 1
  GGML_SYCL_FA_ONEDNN_MAX_KV: 0
  GGML_SYCL_ENABLE_MKL_FA: 1
  GGML_SYCL_MEMTRACE: 0
  GGML_SYCL_MEMTRACE_STEP: 64
  GGML_SYCL_ENABLE_FLASH_ATTN: 1
  GGML_SYCL_ENABLE_GRAPH: 0
  GGML_SYCL_ENABLE_OPT: 1
  GGML_SYCL_XMX_GATHER_TYPES: -1
  GGML_SYCL_XMX_GATHER_SHAPES: 255
  GGML_SYCL_DYNAMIC_PRECISION: F16
  GGML_SYCL_DYNAMIC_REQUIRED_PRECISION: F32
  GGML_SYCL_ENABLE_VMM: 1
  GGML_SYCL_ENABLE_FUSION: 1
  GGML_SYCL_UPLOAD_STAGING_SLOTS: 4
  GGML_SYCL_ENABLE_ESIMD: 1
  GGML_SYCL_MMVQ_WIDE: 1
  GGML_SYCL_PRIORITIZE_DMMV: 0
  GGML_SYCL_USE_ASYNC_MEM_OP: 1
  GGML_SYCL_USE_LEVEL_ZERO_API: 1
  GGML_SYCL_USM_SYSTEM: 0
  GGML_SYCL_ENABLE_HOST_PINNED_MEM: 1
  GGML_SYCL_HOST_PINNED_MEM_2G: 0
  GGML_SYCL_SPARSE_FA: 0
  GGML_SYCL_SPARSE_FA_DEBUG: 0
  GGML_SYCL_SPARSE_FA_MARGIN: 256
Found 2 SYCL devices:
|  |                   |                                       |       |Max    |        |Max  |Global |                     |
|  |                   |                                       |       |compute|Max work|sub  |mem    |                     |
|ID|        Device Type|                                   Name|Version|units  |group   |group|size   |       Driver version|
|--|-------------------|---------------------------------------|-------|-------|--------|-----|-------|---------------------|
| 0| [level_zero:gpu:0]|             Intel Arc Pro B70 Graphics|   20.2|    256|    1024|   32| 34242M|         1.15.38308+1|
| 1| [level_zero:gpu:1]|             Intel Arc Pro B70 Graphics|   20.2|    256|    1024|   32| 34242M|         1.15.38308+1|
SYCL Optimization Feature:
|ID|        Device Type|Reorder|
|--|-------------------|-------|
| 0| [level_zero:gpu:0]|      Y|
| 1| [level_zero:gpu:1]|      Y|
load_backend: loaded SYCL backend from /app/libggml-sycl.so
load_backend: loaded CPU backend from /app/libggml-cpu-zen4.so
| model                          |       size |     params | backend    | ngl | type_k | type_v |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | -----: | -----: | --: | --------------: | -------------------: |
| flint ?B Q8_0                  |  39.39 GiB |    39.79 B | SYCL       | 999 |   q8_0 |   q8_0 |   1 |          pp2048 |      1759.24 ± 14.04 |
| flint ?B Q8_0                  |  39.39 GiB |    39.79 B | SYCL       | 999 |   q8_0 |   q8_0 |   1 |           tg128 |         84.84 ± 0.37 |
| flint ?B Q8_0                  |  39.39 GiB |    39.79 B | SYCL       | 999 |   q8_0 |   q8_0 |   1 | pp2048 @ d45000 |        534.98 ± 2.77 |
| flint ?B Q8_0                  |  39.39 GiB |    39.79 B | SYCL       | 999 |   q8_0 |   q8_0 |   1 |  tg128 @ d45000 |         43.69 ± 0.04 |

build: c7fc50941 (11804)
Build with Macros:
  GGML_SYCL_DNNL: yes
  GGML_SYCL_F16: yes
  GGML_SYCL_FORCE_MMQ: no
  GGML_SYCL_GRAPH: yes
  GGML_SYCL_SUPPORT_LEVEL_ZERO_API: yes
  GGML_SYCL_SUPPORT_VMM: yes
Running with Environment Variables:
  GGML_SYCL_DEBUG: 0
  GGML_SYCL_DEV_DEBUG: 0
  GGML_SYCL_DEV2DEV_MEMCPY: 0 (SYCL API)
  GGML_SYCL_GET_MEM_API: 0 (Level Zero API)
  GGML_SYCL_ENABLE_DNN: 1
  GGML_SYCL_FA_ONEDNN: 1
  GGML_SYCL_FA_ONEDNN_MAX_KV: 0
  GGML_SYCL_ENABLE_MKL_FA: 1
  GGML_SYCL_MEMTRACE: 0
  GGML_SYCL_MEMTRACE_STEP: 64
  GGML_SYCL_ENABLE_FLASH_ATTN: 1
  GGML_SYCL_ENABLE_GRAPH: 0
  GGML_SYCL_ENABLE_OPT: 1
  GGML_SYCL_XMX_GATHER_TYPES: -1
  GGML_SYCL_XMX_GATHER_SHAPES: 255
  GGML_SYCL_DYNAMIC_PRECISION: F16
  GGML_SYCL_DYNAMIC_REQUIRED_PRECISION: F32
  GGML_SYCL_ENABLE_VMM: 1
  GGML_SYCL_ENABLE_FUSION: 1
  GGML_SYCL_UPLOAD_STAGING_SLOTS: 4
  GGML_SYCL_ENABLE_ESIMD: 1
  GGML_SYCL_MMVQ_WIDE: 1
  GGML_SYCL_PRIORITIZE_DMMV: 0
  GGML_SYCL_USE_ASYNC_MEM_OP: 1
  GGML_SYCL_USE_LEVEL_ZERO_API: 1
  GGML_SYCL_USM_SYSTEM: 0
  GGML_SYCL_ENABLE_HOST_PINNED_MEM: 1
  GGML_SYCL_HOST_PINNED_MEM_2G: 0
  GGML_SYCL_SPARSE_FA: 0
  GGML_SYCL_SPARSE_FA_DEBUG: 0
  GGML_SYCL_SPARSE_FA_MARGIN: 256
Found 2 SYCL devices:
|  |                   |                                       |       |Max    |        |Max  |Global |                     |
|  |                   |                                       |       |compute|Max work|sub  |mem    |                     |
|ID|        Device Type|                                   Name|Version|units  |group   |group|size   |       Driver version|
|--|-------------------|---------------------------------------|-------|-------|--------|-----|-------|---------------------|
| 0| [level_zero:gpu:0]|             Intel Arc Pro B70 Graphics|   20.2|    256|    1024|   32| 34242M|         1.15.38308+1|
| 1| [level_zero:gpu:1]|             Intel Arc Pro B70 Graphics|   20.2|    256|    1024|   32| 34242M|         1.15.38308+1|
SYCL Optimization Feature:
|ID|        Device Type|Reorder|
|--|-------------------|-------|
| 0| [level_zero:gpu:0]|      Y|
| 1| [level_zero:gpu:1]|      Y|
load_backend: loaded SYCL backend from /app/libggml-sycl.so
load_backend: loaded CPU backend from /app/libggml-cpu-zen4.so
| model                          |       size |     params | backend    | ngl |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --: | --------------: | -------------------: |
| flint ?B Q8_0                  |  39.39 GiB |    39.79 B | SYCL       | 999 |   1 |          pp2048 |      1757.60 ± 17.88 |
| flint ?B Q8_0                  |  39.39 GiB |    39.79 B | SYCL       | 999 |   1 |           tg128 |         89.48 ± 0.37 |
| flint ?B Q8_0                  |  39.39 GiB |    39.79 B | SYCL       | 999 |   1 | pp2048 @ d45000 |        531.94 ± 7.29 |
| flint ?B Q8_0                  |  39.39 GiB |    39.79 B | SYCL       | 999 |   1 |  tg128 @ d45000 |         54.53 ± 0.10 |

build: c7fc50941 (11804)
## UD-Q4_K_XL, card 1
Build with Macros:
  GGML_SYCL_DNNL: yes
  GGML_SYCL_F16: yes
  GGML_SYCL_FORCE_MMQ: no
  GGML_SYCL_GRAPH: yes
  GGML_SYCL_SUPPORT_LEVEL_ZERO_API: yes
  GGML_SYCL_SUPPORT_VMM: yes
Running with Environment Variables:
  GGML_SYCL_DEBUG: 0
  GGML_SYCL_DEV_DEBUG: 0
  GGML_SYCL_DEV2DEV_MEMCPY: 0 (SYCL API)
  GGML_SYCL_GET_MEM_API: 0 (Level Zero API)
  GGML_SYCL_ENABLE_DNN: 1
  GGML_SYCL_FA_ONEDNN: 1
  GGML_SYCL_FA_ONEDNN_MAX_KV: 0
  GGML_SYCL_ENABLE_MKL_FA: 1
  GGML_SYCL_MEMTRACE: 0
  GGML_SYCL_MEMTRACE_STEP: 64
  GGML_SYCL_ENABLE_FLASH_ATTN: 1
  GGML_SYCL_ENABLE_GRAPH: 0
  GGML_SYCL_ENABLE_OPT: 1
  GGML_SYCL_XMX_GATHER_TYPES: -1
  GGML_SYCL_XMX_GATHER_SHAPES: 255
  GGML_SYCL_DYNAMIC_PRECISION: F16
  GGML_SYCL_DYNAMIC_REQUIRED_PRECISION: F32
  GGML_SYCL_ENABLE_VMM: 1
  GGML_SYCL_ENABLE_FUSION: 1
  GGML_SYCL_UPLOAD_STAGING_SLOTS: 4
  GGML_SYCL_ENABLE_ESIMD: 1
  GGML_SYCL_MMVQ_WIDE: 1
  GGML_SYCL_PRIORITIZE_DMMV: 0
  GGML_SYCL_USE_ASYNC_MEM_OP: 1
  GGML_SYCL_USE_LEVEL_ZERO_API: 1
  GGML_SYCL_USM_SYSTEM: 0
  GGML_SYCL_ENABLE_HOST_PINNED_MEM: 1
  GGML_SYCL_HOST_PINNED_MEM_2G: 0
  GGML_SYCL_SPARSE_FA: 0
  GGML_SYCL_SPARSE_FA_DEBUG: 0
  GGML_SYCL_SPARSE_FA_MARGIN: 256
Found 1 SYCL devices:
|  |                   |                                       |       |Max    |        |Max  |Global |                     |
|  |                   |                                       |       |compute|Max work|sub  |mem    |                     |
|ID|        Device Type|                                   Name|Version|units  |group   |group|size   |       Driver version|
|--|-------------------|---------------------------------------|-------|-------|--------|-----|-------|---------------------|
| 0| [level_zero:gpu:0]|             Intel Arc Pro B70 Graphics|   20.2|    256|    1024|   32| 34242M|         1.15.38308+1|
SYCL Optimization Feature:
|ID|        Device Type|Reorder|
|--|-------------------|-------|
| 0| [level_zero:gpu:0]|      Y|
load_backend: loaded SYCL backend from /app/libggml-sycl.so
load_backend: loaded CPU backend from /app/libggml-cpu-zen4.so
| model                          |       size |     params | backend    | ngl | type_k | type_v |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | -----: | -----: | --: | --------------: | -------------------: |
| flint ?B Q4_K - Medium         |  23.33 GiB |    39.79 B | SYCL       | 999 |   q8_0 |   q8_0 |   1 |          pp2048 |       1550.89 ± 7.74 |
| flint ?B Q4_K - Medium         |  23.33 GiB |    39.79 B | SYCL       | 999 |   q8_0 |   q8_0 |   1 |           tg128 |         85.87 ± 0.08 |
| flint ?B Q4_K - Medium         |  23.33 GiB |    39.79 B | SYCL       | 999 |   q8_0 |   q8_0 |   1 | pp2048 @ d45000 |        485.60 ± 0.19 |
| flint ?B Q4_K - Medium         |  23.33 GiB |    39.79 B | SYCL       | 999 |   q8_0 |   q8_0 |   1 |  tg128 @ d45000 |         45.70 ± 0.03 |

build: c7fc50941 (11804)
Build with Macros:
  GGML_SYCL_DNNL: yes
  GGML_SYCL_F16: yes
  GGML_SYCL_FORCE_MMQ: no
  GGML_SYCL_GRAPH: yes
  GGML_SYCL_SUPPORT_LEVEL_ZERO_API: yes
  GGML_SYCL_SUPPORT_VMM: yes
Running with Environment Variables:
  GGML_SYCL_DEBUG: 0
  GGML_SYCL_DEV_DEBUG: 0
  GGML_SYCL_DEV2DEV_MEMCPY: 0 (SYCL API)
  GGML_SYCL_GET_MEM_API: 0 (Level Zero API)
  GGML_SYCL_ENABLE_DNN: 1
  GGML_SYCL_FA_ONEDNN: 1
  GGML_SYCL_FA_ONEDNN_MAX_KV: 0
  GGML_SYCL_ENABLE_MKL_FA: 1
  GGML_SYCL_MEMTRACE: 0
  GGML_SYCL_MEMTRACE_STEP: 64
  GGML_SYCL_ENABLE_FLASH_ATTN: 1
  GGML_SYCL_ENABLE_GRAPH: 0
  GGML_SYCL_ENABLE_OPT: 1
  GGML_SYCL_XMX_GATHER_TYPES: -1
  GGML_SYCL_XMX_GATHER_SHAPES: 255
  GGML_SYCL_DYNAMIC_PRECISION: F16
  GGML_SYCL_DYNAMIC_REQUIRED_PRECISION: F32
  GGML_SYCL_ENABLE_VMM: 1
  GGML_SYCL_ENABLE_FUSION: 1
  GGML_SYCL_UPLOAD_STAGING_SLOTS: 4
  GGML_SYCL_ENABLE_ESIMD: 1
  GGML_SYCL_MMVQ_WIDE: 1
  GGML_SYCL_PRIORITIZE_DMMV: 0
  GGML_SYCL_USE_ASYNC_MEM_OP: 1
  GGML_SYCL_USE_LEVEL_ZERO_API: 1
  GGML_SYCL_USM_SYSTEM: 0
  GGML_SYCL_ENABLE_HOST_PINNED_MEM: 1
  GGML_SYCL_HOST_PINNED_MEM_2G: 0
  GGML_SYCL_SPARSE_FA: 0
  GGML_SYCL_SPARSE_FA_DEBUG: 0
  GGML_SYCL_SPARSE_FA_MARGIN: 256
Found 1 SYCL devices:
|  |                   |                                       |       |Max    |        |Max  |Global |                     |
|  |                   |                                       |       |compute|Max work|sub  |mem    |                     |
|ID|        Device Type|                                   Name|Version|units  |group   |group|size   |       Driver version|
|--|-------------------|---------------------------------------|-------|-------|--------|-----|-------|---------------------|
| 0| [level_zero:gpu:0]|             Intel Arc Pro B70 Graphics|   20.2|    256|    1024|   32| 34242M|         1.15.38308+1|
SYCL Optimization Feature:
|ID|        Device Type|Reorder|
|--|-------------------|-------|
| 0| [level_zero:gpu:0]|      Y|
load_backend: loaded SYCL backend from /app/libggml-sycl.so
load_backend: loaded CPU backend from /app/libggml-cpu-zen4.so
| model                          |       size |     params | backend    | ngl |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --: | --------------: | -------------------: |
| flint ?B Q4_K - Medium         |  23.33 GiB |    39.79 B | SYCL       | 999 |   1 |          pp2048 |       1543.34 ± 8.24 |
| flint ?B Q4_K - Medium         |  23.33 GiB |    39.79 B | SYCL       | 999 |   1 |           tg128 |         90.18 ± 0.12 |
| flint ?B Q4_K - Medium         |  23.33 GiB |    39.79 B | SYCL       | 999 |   1 | pp2048 @ d45000 |        488.50 ± 0.27 |
| flint ?B Q4_K - Medium         |  23.33 GiB |    39.79 B | SYCL       | 999 |   1 |  tg128 @ d45000 |         57.81 ± 0.08 |

build: c7fc50941 (11804)
## Recursive q4_1, card 1
Build with Macros:
  GGML_SYCL_DNNL: yes
  GGML_SYCL_F16: yes
  GGML_SYCL_FORCE_MMQ: no
  GGML_SYCL_GRAPH: yes
  GGML_SYCL_SUPPORT_LEVEL_ZERO_API: yes
  GGML_SYCL_SUPPORT_VMM: yes
Running with Environment Variables:
  GGML_SYCL_DEBUG: 0
  GGML_SYCL_DEV_DEBUG: 0
  GGML_SYCL_DEV2DEV_MEMCPY: 0 (SYCL API)
  GGML_SYCL_GET_MEM_API: 0 (Level Zero API)
  GGML_SYCL_ENABLE_DNN: 1
  GGML_SYCL_FA_ONEDNN: 1
  GGML_SYCL_FA_ONEDNN_MAX_KV: 0
  GGML_SYCL_ENABLE_MKL_FA: 1
  GGML_SYCL_MEMTRACE: 0
  GGML_SYCL_MEMTRACE_STEP: 64
  GGML_SYCL_ENABLE_FLASH_ATTN: 1
  GGML_SYCL_ENABLE_GRAPH: 0
  GGML_SYCL_ENABLE_OPT: 1
  GGML_SYCL_XMX_GATHER_TYPES: -1
  GGML_SYCL_XMX_GATHER_SHAPES: 255
  GGML_SYCL_DYNAMIC_PRECISION: F16
  GGML_SYCL_DYNAMIC_REQUIRED_PRECISION: F32
  GGML_SYCL_ENABLE_VMM: 1
  GGML_SYCL_ENABLE_FUSION: 1
  GGML_SYCL_UPLOAD_STAGING_SLOTS: 4
  GGML_SYCL_ENABLE_ESIMD: 1
  GGML_SYCL_MMVQ_WIDE: 1
  GGML_SYCL_PRIORITIZE_DMMV: 0
  GGML_SYCL_USE_ASYNC_MEM_OP: 1
  GGML_SYCL_USE_LEVEL_ZERO_API: 1
  GGML_SYCL_USM_SYSTEM: 0
  GGML_SYCL_ENABLE_HOST_PINNED_MEM: 1
  GGML_SYCL_HOST_PINNED_MEM_2G: 0
  GGML_SYCL_SPARSE_FA: 0
  GGML_SYCL_SPARSE_FA_DEBUG: 0
  GGML_SYCL_SPARSE_FA_MARGIN: 256
Found 1 SYCL devices:
|  |                   |                                       |       |Max    |        |Max  |Global |                     |
|  |                   |                                       |       |compute|Max work|sub  |mem    |                     |
|ID|        Device Type|                                   Name|Version|units  |group   |group|size   |       Driver version|
|--|-------------------|---------------------------------------|-------|-------|--------|-----|-------|---------------------|
| 0| [level_zero:gpu:0]|             Intel Arc Pro B70 Graphics|   20.2|    256|    1024|   32| 34242M|         1.15.38308+1|
SYCL Optimization Feature:
|ID|        Device Type|Reorder|
|--|-------------------|-------|
| 0| [level_zero:gpu:0]|      Y|
load_backend: loaded SYCL backend from /app/libggml-sycl.so
load_backend: loaded CPU backend from /app/libggml-cpu-zen4.so
| model                          |       size |     params | backend    | ngl |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --: | --------------: | -------------------: |
| flint ?B Q4_1                  |  24.20 GiB |    39.79 B | SYCL       | 999 |   1 |          pp2048 |      1101.11 ± 10.59 |
| flint ?B Q4_1                  |  24.20 GiB |    39.79 B | SYCL       | 999 |   1 |           tg128 |         84.44 ± 0.25 |
| flint ?B Q4_1                  |  24.20 GiB |    39.79 B | SYCL       | 999 |   1 | pp2048 @ d45000 |        443.48 ± 0.81 |
| flint ?B Q4_1                  |  24.20 GiB |    39.79 B | SYCL       | 999 |   1 |  tg128 @ d45000 |         55.10 ± 0.05 |

build: c7fc50941 (11804)
## UD-Q4_K_XL, both cards (layer split)
Build with Macros:
  GGML_SYCL_DNNL: yes
  GGML_SYCL_F16: yes
  GGML_SYCL_FORCE_MMQ: no
  GGML_SYCL_GRAPH: yes
  GGML_SYCL_SUPPORT_LEVEL_ZERO_API: yes
  GGML_SYCL_SUPPORT_VMM: yes
Running with Environment Variables:
  GGML_SYCL_DEBUG: 0
  GGML_SYCL_DEV_DEBUG: 0
  GGML_SYCL_DEV2DEV_MEMCPY: 0 (SYCL API)
  GGML_SYCL_GET_MEM_API: 0 (Level Zero API)
  GGML_SYCL_ENABLE_DNN: 1
  GGML_SYCL_FA_ONEDNN: 1
  GGML_SYCL_FA_ONEDNN_MAX_KV: 0
  GGML_SYCL_ENABLE_MKL_FA: 1
  GGML_SYCL_MEMTRACE: 0
  GGML_SYCL_MEMTRACE_STEP: 64
  GGML_SYCL_ENABLE_FLASH_ATTN: 1
  GGML_SYCL_ENABLE_GRAPH: 0
  GGML_SYCL_ENABLE_OPT: 1
  GGML_SYCL_XMX_GATHER_TYPES: -1
  GGML_SYCL_XMX_GATHER_SHAPES: 255
  GGML_SYCL_DYNAMIC_PRECISION: F16
  GGML_SYCL_DYNAMIC_REQUIRED_PRECISION: F32
  GGML_SYCL_ENABLE_VMM: 1
  GGML_SYCL_ENABLE_FUSION: 1
  GGML_SYCL_UPLOAD_STAGING_SLOTS: 4
  GGML_SYCL_ENABLE_ESIMD: 1
  GGML_SYCL_MMVQ_WIDE: 1
  GGML_SYCL_PRIORITIZE_DMMV: 0
  GGML_SYCL_USE_ASYNC_MEM_OP: 1
  GGML_SYCL_USE_LEVEL_ZERO_API: 1
  GGML_SYCL_USM_SYSTEM: 0
  GGML_SYCL_ENABLE_HOST_PINNED_MEM: 1
  GGML_SYCL_HOST_PINNED_MEM_2G: 0
  GGML_SYCL_SPARSE_FA: 0
  GGML_SYCL_SPARSE_FA_DEBUG: 0
  GGML_SYCL_SPARSE_FA_MARGIN: 256
Found 2 SYCL devices:
|  |                   |                                       |       |Max    |        |Max  |Global |                     |
|  |                   |                                       |       |compute|Max work|sub  |mem    |                     |
|ID|        Device Type|                                   Name|Version|units  |group   |group|size   |       Driver version|
|--|-------------------|---------------------------------------|-------|-------|--------|-----|-------|---------------------|
| 0| [level_zero:gpu:0]|             Intel Arc Pro B70 Graphics|   20.2|    256|    1024|   32| 34242M|         1.15.38308+1|
| 1| [level_zero:gpu:1]|             Intel Arc Pro B70 Graphics|   20.2|    256|    1024|   32| 34242M|         1.15.38308+1|
SYCL Optimization Feature:
|ID|        Device Type|Reorder|
|--|-------------------|-------|
| 0| [level_zero:gpu:0]|      Y|
| 1| [level_zero:gpu:1]|      Y|
load_backend: loaded SYCL backend from /app/libggml-sycl.so
load_backend: loaded CPU backend from /app/libggml-cpu-zen4.so
| model                          |       size |     params | backend    | ngl |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --: | --------------: | -------------------: |
| flint ?B Q4_K - Medium         |  23.33 GiB |    39.79 B | SYCL       | 999 |   1 |          pp2048 |      1559.52 ± 11.54 |
| flint ?B Q4_K - Medium         |  23.33 GiB |    39.79 B | SYCL       | 999 |   1 |           tg128 |         91.21 ± 0.03 |
| flint ?B Q4_K - Medium         |  23.33 GiB |    39.79 B | SYCL       | 999 |   1 | pp2048 @ d45000 |        512.68 ± 1.58 |
| flint ?B Q4_K - Medium         |  23.33 GiB |    39.79 B | SYCL       | 999 |   1 |  tg128 @ d45000 |         55.04 ± 0.08 |

build: c7fc50941 (11804)
