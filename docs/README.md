# 项目文档

本项目文档与源码同仓维护。设计文档统一放在 `docs/` 下，通过状态标注区分时效：

| 状态 | 含义 |
| --- | --- |
| `proposal` | 历史设计提案，仅作参考，不代表当前实现。 |
| `superseded` | 已被后续方案取代，保留供追溯。 |
| `implemented` | 方案已落地，对应实现可在仓库中找到。 |

## 文档索引

| 文档 | 状态 | 说明 |
| --- | --- | --- |
| `rpi4-apriltag-optimization-design.md` | proposal | 树莓派4 视觉定位手写优化设计方案（2026-05）。 |
| `cnn-pose-estimation-design.md` | proposal | CNN 位姿估计方案设想，覆盖传统方法的失效域（2026-05）。 |
| `superpowers/specs/2026-04-25-lightweight-structure-rescue-design.md` | superseded | 轻量化结构重构设计，已被当前包结构取代。 |
| `superpowers/specs/2026-08-02-refactor-opensource-design.md` | implemented | 开源化重构设计（分层收敛、pipeline 优化、绘制统一、工程化），已随 2026-08-02 提交落地。 |

## 文档规范

- 项目语言约定为中文 docstring / 文档；新增代码注释与接口文档用英文。
- 新设计先写 spec 再实现，spec 完成后更新其状态标注。
- 与对外 SDK（`release/`）相关的接口变化，需同步 `release/README.md` 和根 `README.md`。
