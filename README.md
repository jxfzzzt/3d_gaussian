# gsflower：用 Python 代码直接建模的花

不拍照、不训练、不用生成模型：一朵香水百合（'Stargazer' 型东方百合）完全由 Python 代码写出来。
同一份描述有两种输出：

- **3D 高斯**：标准 3D Gaussian Splatting `.ply`（原版 3DGS 的文件格式），光照已烘焙。
- **多边形网格**：`.glb`（glTF 2.0），带 UV、颜色贴图和法线贴图，Blender 可直接导入并编辑。

| 文件 | 内容 |
|---|---|
| `out/lily.ply` | 高斯版：1,653,528 个高斯，球谐 2 阶，271 MB |
| `out/lily.json` | 高斯版的说明：朝向、单位、各部分数量、预设视角 |
| `out/lily.glb` | 网格版：42 个物体，377,129 个四边面，68 张贴图，29 MB |
| `out/hero_flower.png` `hero_heart.png` `hero_plant.png` `hero_back.png` | 高斯版的正面、花心特写、整株、背面 |
| `out/turntable.mp4` | 高斯版绕花一周的视频（96 帧） |
| `out/mesh_flower.png` `mesh_heart.png` `mesh_back.png` | 网格版，从 `.glb` 文件读回来画的，视角与上面三张相同 |

模型包含：6 片花被片（波浪边、平行脉、凸起的深色乳突斑点、喉部的绿色蜜腺沟），6 枚雄蕊（花丝 +
沾满花粉的花药），雌蕊（带棱的子房、花柱、三裂柱头），两个花苞，带紫褐色斑纹的茎和 14 片叶。

## 运行

只依赖 `numpy` 和 `pillow`（导出视频另需 `imageio-ffmpeg`）。本机用的是 miniforge 的 `py3.12` 环境：

```bash
cd /Users/zhouzhuotong/python_projects/3d_gaussian
PY=~/miniforge3/envs/py3.12/bin/python

# 高斯
$PY -m gsflower build                                  # 建模 + 烘焙光照 -> out/lily.ply，约 75 秒
$PY -m gsflower render out/lily.ply --view flower --azimuth 8 --elevation 14 --size 1500
$PY -m gsflower render out/lily.ply --view heart  --azimuth 10 --elevation 25   # 花心特写
$PY -m gsflower turntable out/lily.ply --view bloom --frames 96                 # 转台视频
$PY -m gsflower info out/lily.ply

# 网格
$PY -m gsflower mesh                                   # 铺网格 + 烘焙贴图 -> out/lily.glb，约 60 秒
$PY -m gsflower preview-mesh out/lily.glb --view flower --azimuth 8 --elevation 14

$PY -m pytest -q                                       # 25 项测试
```

`build` 的主要参数：

| 参数 | 作用 |
|---|---|
| `--quality 1.0` | 高斯密度，只改密度不改形状。数量随它的平方增长：0.5 约 42 万个，1.0 约 165 万个 |
| `--sh-degree 2` | 球谐阶数，见下表 |
| `--seed 7` | 换一个种子就长出另一株（花瓣弯度、斑点位置、叶片都不同） |
| `--up -y` | 文件里哪个轴朝上。`-y` 是 3DGS 训练输出的惯例；也可选 `+y`、`+z` |
| `--unit 0.01` | 每毫米对应多少场景单位（默认整株约 4.4 个单位高） |

球谐阶数的取舍（文件大小按 quality 1.0 计；误差在 quality 0.5 下测得，显示值 0..1 的均方根）：

| 阶数 | 文件 | 拟合误差 | 说明 |
|---|---|---|---|
| 0 | 112 MB | 0.050 | 颜色不随视角变，花瓣正面和背面只能是同一个颜色，不推荐 |
| 1 | 172 MB | 0.025 | 正面深红、背面浅粉已经分得开 |
| 2 | 271 MB | 0.021 | 默认 |
| 3 | 410 MB | 0.014 | 最准 |

`mesh` 的主要参数：

| 参数 | 作用 |
|---|---|
| `--detail 1.0` | 面的密度，面数随它的平方增长。0.5 约 9.4 万个四边面 |
| `--texture 2048` | 最大贴图的边长（花被片用这个尺寸，其余部件按比例更小） |
| `--seed 7` | 与 `build` 用同一个种子，得到的就是同一朵花 |

## 在 Blender 里用网格版

`File > Import > glTF 2.0`，选 `out/lily.glb`。导入后：

- **42 个独立物体**，按 `Flower`、`Buds`、`Stem`、`Leaves` 四个父节点分组，命名如 `tepal_inner_1`、
  `anther_3`、`leaf_7`。每个物体的原点在它的基部（花药等闭合体在一端），可以单独旋转一片花瓣或一片叶。
- **真实尺寸**：单位是米，整株高约 0.44 m，z 轴朝上，花朝向 -y（正视图）。
- **规则的四边面拓扑**：glTF 只能存三角面，所以每个四边面存成了两个三角面。全选后 `Alt+J`
  （Tris to Quads）即可还原成四边面，循环边沿花瓣的长和宽两个方向走。
- **每个部件都是封闭的实体**：花瓣和叶有真实厚度（中间约 0.5 mm，到边缘收拢为零），不是单层面片。
- **材质**：每个物体一个 Principled BSDF 材质，带颜色贴图；花被片、叶、花药另带法线贴图
  （脉纹、乳突、花粉颗粒这些比面片更细的起伏）。
- 花瓣的透光感 glTF 表达不了，需要的话在材质里把 Subsurface 调到 0.1 到 0.2。
- UV 接缝处和正反面交界处的顶点是分开的；要做细分或雕刻前先 `Merge by Distance`。

网格版**没有在 Blender 里实测**（本机没有 Blender）。已做的验证见下面"验证"一节。

## 怎么看高斯版的 .ply

- 任何支持标准 3DGS `.ply` 的查看器都可以，例如把文件拖进 SuperSplat 的网页编辑器。
- 文件默认用 3DGS 的惯例：y 轴朝下，花朝向 -z。查看器如果显示倒了，用 `--up +y` 或 `--up +z` 重新导出。
- 本工程自带的 `render` 是按原版 3DGS 光栅化器逐步实现的 numpy 版本，所以它出的图就是标准查看器里应有的样子。
- Blender 自带的 PLY 导入只会把它读成一堆没有颜色的点；要在 Blender 里用，请用网格版。

## 原理

花的每个部件只描述一次（`parts.py`、`lily.py`）：一个参数曲面 `f(u, v)` 加一个颜色函数。例如一片
花被片是"一个平面轮廓，沿中脉按给定的倾角曲线弯起来，横截面卷成弧，再叠加波浪边、中脉沟、脉纹和
乳突的起伏"；颜色按到边缘的距离从深红过渡到粉、再到白边。这份描述不关心最后输出成什么。

**输出成高斯**

1. **曲面 -> 高斯**（`sampling.py`）。在参数平面上铺一层均匀的六边形点阵，每个采样点放一个高斯，
   它的形状是"参数平面上的小圆盘经过 `f` 之后的像"：用 `f` 的雅可比矩阵算出切平面里的两个主方向和
   拉伸量，法向上压得很薄。这样无论曲面怎么弯，扁平的高斯都能无缝铺满。
2. **光照烘焙**（`shading.py`）。3DGS 文件里没有灯，每个高斯自带"从各个方向看是什么颜色"。所以先把
   所有高斯投到深度图里，算出两盏灯的阴影和 72 个方向的天空光遮蔽；再对每个高斯算出从 96 个方向
   看到的颜色（花瓣正反两面、透光、叶面高光、丝绒感）；最后用球谐函数做最小二乘拟合。
3. **导出**（`cloud.py`）。写成原版 3DGS 的二进制 `.ply`。

**输出成网格**（`mesh.py`）

1. **曲面 -> 四边面**。在同一个曲面上按规则网格取点，相邻四个点连成一个面；参数 `(u, v)` 直接就是
   UV。薄片（花瓣、叶）生成正反两层并在边缘合拢，管和闭合体自动封口。
2. **颜色函数 -> 贴图**。对贴图的每个像素求一次颜色函数。
3. **细起伏 -> 法线贴图**。脉纹、乳突这类比面片更细的起伏不进几何，按曲面的度量换算成切线空间法线。
4. **导出**。写成一个 `.glb`，贴图嵌在文件里。不烘焙光照，交给打开它的软件去算。

```
gsflower/
  parts.py      部件：描述一次，输出两种（Sheet 薄片 / Tube 管 / Blob 闭合体）
  lily.py       百合：花被片、雄蕊、雌蕊、花苞、叶、茎
  noise.py      梯度噪声
  sampling.py   曲面 -> 贴合表面的高斯
  splats.py     建模阶段的高斯（几何 + 材质）
  shading.py    阴影、天空光遮蔽、透光，烘焙成球谐
  sh.py         球谐基（与原版 3DGS 的约定一致）
  cloud.py      成品高斯 + .ply 读写
  render.py     高斯的参考渲染器（numpy）
  mesh.py       曲面 -> 网格、UV、贴图，写 .glb
  meshview.py   把 .glb 读回来并画出来（用于检查）
  cli.py        命令行
```

## 验证

- 高斯渲染器与解析解对比；`.ply` 读写往返；曲面采样的协方差与雅可比一致。
- 网格的每个部件都是封闭实体：每条边恰好被两个面共用且方向相反，体积为正（法线朝外）。
- 法线贴图的方向：把一个已知的凸起烘焙成法线贴图，再按渲染器的做法（由 UV 推出切线空间）解码，
  与真实法线的夹角最大不到 2.5 度，镜像的 UV 也成立。
- `.glb` 的结构（文件头、分块对齐、访问器、嵌入图片）逐项检查，并能读回与写入完全相同的三角面。
- 两种输出是同一朵花：高斯的中心都落在网格表面上（99% 在 2.5 mm 以内，网格顶点间距约 2 mm 时），
  换一个密度仍然成立，换一个种子则不成立。
- `out/mesh_*.png` 是从 `.glb` 文件读回来画的，与高斯版同视角的图逐一对照过。

## 写一个新的物体

```python
import numpy as np
from gsflower import mesh
from gsflower.parts import Blob, Material

# 一颗带五道棱的浆果：单位球面 -> 空间的映射，加一个颜色函数
berry = Blob(
    name="berry", group="fruit", material=Material(roughness=0.3), spacing=0.2, cell=0.5,
    shape=lambda q: 8.0 * q * (1.0 + 0.1 * np.cos(5.0 * np.arctan2(q[:, 1], q[:, 0])))[:, None],
    color=lambda q: np.tile([0.6, 0.05, 0.1], (len(q), 1)),
    area=4 * np.pi * 8.0**2,
)
gaussians = berry.splats(quality=1.0, rng=np.random.default_rng(0))   # 高斯
polygons = mesh.mesh_part(berry)                                      # 网格 + 贴图
mesh.write_glb("out/berry.glb", [polygons], name="Berry")
```

高斯还要经过 `shading.bake` 和 `GaussianCloud.save_ply` 才成为 `.ply`（参考 `cli.build_cloud`）。

## 局限

- 高斯版的光照是烘焙死的，放进别的场景不能重新打光；它也不是网格，不能编辑。
- 网格版没有花粉的绒毛感（花药是光滑的胶囊加法线贴图），也没有骨骼绑定。
- 高斯间距 0.15 到 0.3 mm，镜头推得比花心特写更近时会看出单个高斯。
- 所有细节都来自手写的规则。换一种花要另写一个 `lily.py` 这样的模块，不像生成模型那样给一句话就行。
- 两种文件都只用自带的检查工具验证过，没有在第三方查看器和 Blender 里实测。
