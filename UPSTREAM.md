# Upstream inspection

FORGE uses original procedural geometry, motion, model weights and integration code. The inspected upstream code, weights, and assets are absent from its distribution. Recorded revisions identify inspection or conceptual context. They are independent of FORGE benchmark evidence.

| Source | Inspected revision | Interface and licence |
|---|---|---|
| [SONAPSE-SUPERMIX-GEOMETRIA](https://github.com/kai9987kai/SONAPSE-SUPERMIX-GEOMETRIA) | `4a302d366bb1341b25fd224cb227dcef35cda8db` | MIT code. GMTR C99 and JS are GRU navigation runtimes. The locally published weights have distinct licensing and download requirements in the upstream audit. |
| [SONAPSE-PICO](https://github.com/kai9987kai/SONAPSE-PICO) | `7ccd50b0928092ebb5676b99b68306b6535a6d24` | PICO v1 stores named quantized tensors and validates a SHA-256 footer. The inspected checkout lacked a root licence file. The AEGIS vendor copy includes MIT terms for its SONAPSE-PICO source. No conclusion about upstream weight redistribution follows from that code licence. |
| [SONAPSE-PICO2](https://github.com/kai9987kai/SONAPSE-PICO2) | `3073cd9a99dadf1f26508b63c38a0ab48de3632c` | MIT project. C99 recurrent policy, packed model loading and scratch lifecycle. The frozen historical model files follow their original terms. |
| [Pico2-Prometheus](https://github.com/kai9987kai/Pico2-Prometheus) | `b517a506d51c2fc94a08afe6818781801c37b0d8` | MIT project. Reviewed C99 packed inference and the distinction between storage and runtime precision. |
| [AEGIS vendor mirror of Neon runtime](https://github.com/kai9987kai/SONAPSE-AEGIS/tree/1c45c3831f07112b3fd235ad27727a761f17d5ef/native/vendor/neon) | `1c45c3831f07112b3fd235ad27727a761f17d5ef` | Vendored packed C99 code has its own MIT notice. Prometheus records original source prefix `817aab4556`. The standalone repository URL failed; the mirror was accessible. |
| [SONAPSE-central](https://github.com/kai9987kai/SONAPSE-central) | `b7f519ed9e98eb77d462718308eca19b36c8f5bb` | MIT source. Research registry and evidence conventions without a matching cloth solver contract. |
| [SUPERMIX-central](https://github.com/kai9987kai/SUPERMIX-central) | `7e037f979b61897d0368dc91699757bceb01a34e` | MIT source. Registry and research orchestration. FORGE uses its own local pack-resolution contract. |
| [NeDO project](https://zhoujingyu.com/nedo/) and [reference code](https://github.com/zhojyu/nedo) | `50b39c715a5ccbe2599a58eaea6a425e58de780c` | Reference code is Apache-2.0. The paper motivates learning from incremental potential and interleaving collision handling. FORGE's scalar preconditioner, training corpus and results are independent. |
| [Community NeDO WebGPU](https://github.com/scottstts/NeDO-Web-Sim) | `b784ffbebee32c4c663628b9915c89212fee7078` | Apache-2.0 repository code. No external shaders, checkpoints, or assets were used. |
| [Paolo Rosson's phone demonstration](https://x.com/redp314/status/2130027338125721705) | Post supplied in the build prompt | Direct access failed. FORGE uses the design principles stated in the prompt. No phone throughput, RAM figure, source, model, or proprietary engine is used. |

The PICO v1 container can represent the raw tensor values. Its existing navigation loader has no cloth feature and operator semantics. FORGE uses the separate `forge-mlp-v1` companion format and changes no PICO parsing or files. Future cross-runtime work needs an explicitly agreed operator and feature contract, verified tensor fixtures, and separate approval for any redistributed weights.
