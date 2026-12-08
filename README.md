# gsflower：用 Python 代码直接建模的 3D 高斯花朵

不拍照、不训练、不用生成模型：一朵香水百合（'Stargazer' 型东方百合）完全由 Python 代码写出来，
输出是标准的 3D Gaussian Splatting `.ply`（原版 3DGS 的文件格式）。

| 文件 | 内容 |
|---|---|
| `out/lily.ply` | 成品：1,638,637 个高斯，球谐 2 阶，269 MB |
| `out/lily.json` | 说明：朝向、单位、各部分数量、预设视角 |
| `out/hero_flower.png` `hero_heart.png` `hero_plant.png` `hero_back.png` | 正面、花心特写、整株、背面 |
| `out/turntable.mp4` | 绕花一周的视频（96 帧） |

模型包含：6 片花被片（波浪边、平行脉、凸起的深色乳突斑点、喉部的绿色蜜腺沟），6 枚雄蕊（花丝 +
沾满花粉的花药），雌蕊（带棱的子房、花柱、三裂柱头），两个花苞，带紫褐色斑纹的茎和 14 片叶。

## 运行

只依赖 `numpy` 和 `pillow`（导出视频另需 `imageio-ffmpeg`）。本机用的是 miniforge 的 `py3.12` 环境：

```bash
cd /Users/zhouzhuotong/python_projects/3d_gaussian
PY=~/miniforge3/envs/py3.12/bin/python

$PY -m gsflower build                                  # 建模 + 烘焙光照 -> out/lily.ply，约 75 秒
$PY -m gsflower render out/lily.ply --view flower --azimuth 8 --elevation 14 --size 1500
$PY -m gsflower render out/lily.ply --view heart  --azimuth 10 --elevation 25   # 花心特写
$PY -m gsflower turntable out/lily.ply --view bloom --frames 96                 # 转台视频
$PY -m gsflower info out/lily.ply
$PY -m pytest -q                                       # 19 项测试
```

`build` 的主要参数：

| 参数 | 作用 |
|---|---|
| `--quality 1.0` | 高斯密度。数量随它的平方增长：0.5 约 41 万个，1.0 约 164 万个 |
| `--sh-degree 2` | 球谐阶数，见下表 |
| `--seed 7` | 换一个种子就长出另一株（花瓣弯度、斑点位置、叶片都不同） |
| `--up -y` | 文件里哪个轴朝上。`-y` 是 3DGS 训练输出的惯例；也可选 `+y`、`+z` |
| `--unit 0.01` | 每毫米对应多少场景单位（默认整株约 4.4 个单位高） |

球谐阶数的取舍（文件大小按 quality 1.0 计；误差在 quality 0.5 下测得，显示值 0..1 的均方根）：

| 阶数 | 文件 | 拟合误差 | 说明 |
|---|---|---|---|
| 0 | 111 MB | 0.051 | 颜色不随视角变，花瓣正面和背面只能是同一个颜色，不推荐 |
| 1 | 170 MB | 0.026 | 正面深红、背面浅粉已经分得开 |
| 2 | 269 MB | 0.021 | 默认 |
| 3 | 406 MB | 0.015 | 最准 |

## 怎么看这个 .ply

- 任何支持标准 3DGS `.ply` 的查看器都可以，例如把文件拖进 SuperSplat 的网页编辑器。
- 文件默认用 3DGS 的惯例：y 轴朝下，花朝向 -z。查看器如果显示倒了，用 `--up +y` 或 `--up +z` 重新导出。
- 本工程自带的 `render` 是按原版 3DGS 光栅化器逐步实现的 numpy 版本，所以它出的图就是标准查看器里应有的样子。

## 原理

3DGS 的常规用法是从照片优化出高斯。这里反过来，三步都是确定性的代码：

1. **曲面 -> 高斯**（`sampling.py`）。每个部件是一个参数曲面 `f(u, v)`。在参数平面上铺一层均匀的
   六边形点阵，每个采样点放一个高斯，它的形状是"参数平面上的小圆盘经过 `f` 之后的像"：用 `f` 的
   雅可比矩阵算出切平面里的两个主方向和拉伸量，法向上压得很薄。这样无论曲面怎么弯，扁平的高斯都能
   无缝铺满。管状物（茎、花丝）和闭合体（花药、花苞、柱头）用同一套办法。
2. **光照烘焙**（`shading.py`）。3DGS 文件里没有灯，每个高斯自带"从各个方向看是什么颜色"。所以先把
   所有高斯投到深度图里，算出两盏灯的阴影和 72 个方向的天空光遮蔽；再对每个高斯算出从 96 个方向
   看到的颜色（花瓣正反两面、透光、叶面高光、丝绒感）；最后用球谐函数做最小二乘拟合。
3. **导出**（`cloud.py`）。写成原版 3DGS 的二进制 `.ply`：位置、对数尺度、四元数、logit 不透明度、
   球谐系数。

花本身在 `lily.py`：形状和颜色都是同一组曲面参数的函数。例如一片花被片是"一个平面轮廓，沿中脉按
给定的倾角曲线弯起来，横截面卷成弧，再叠加波浪边、中脉沟、脉纹和乳突的起伏"；颜色按到边缘的
距离从深红过渡到粉、再到白边。

```
gsflower/
  sampling.py   曲面/管/闭合体 -> 贴合表面的高斯
  splats.py     建模阶段的高斯（几何 + 材质）
  lily.py       百合：花被片、雄蕊、雌蕊、花苞、叶、茎
  noise.py      梯度噪声
  shading.py    阴影、天空光遮蔽、透光，烘焙成球谐
  sh.py         球谐基（与原版 3DGS 的约定一致）
  cloud.py      成品高斯 + .ply 读写
  render.py     参考渲染器（numpy）
  cli.py        命令行
```

## 写一个新的物体

```python
import numpy as np
from gsflower import sampling as sp
from gsflower.splats import Splats

rng = np.random.default_rng(0)
# 一张 40 x 20 mm、带波纹的薄片，每 0.2 mm 一个高斯
uv = sp.hex_grid(0, 40, -10, 10, 0.2, rng)
f = lambda u, v: np.stack([u, v, 1.5 * np.sin(u / 4) * np.cos(v / 5)], axis=1)
xyz, axes, scale = sp.surface(f, uv, 0.2)
sheet = Splats.make(xyz, axes, scale, albedo=(0.8, 0.2, 0.3), two_sided=True, translucency=0.4)
```

多个部件用 `Splats.concat` 合并，再交给 `shading.bake` 和 `GaussianCloud.save_ply`（参考 `cli.build_cloud`）。

## 局限

- 光照是烘焙死的，放进别的场景不能重新打光。
- 它是高斯，不是网格：没有拓扑、UV 和骨骼，不能直接当 Blender 的建模资产用。
- 高斯间距 0.15 到 0.3 mm，镜头推得比花心特写更近时会看出单个高斯。
- 所有细节都来自手写的规则。换一种花要另写一个 `lily.py` 这样的模块，不像生成模型那样给一句话就行。
- 渲染结果只用自带的参考渲染器验证过，没有在第三方查看器里实测。
