# 场景架构改造计划

> 状态：**阶段 0–4 已完成**，包括阶段 4 要求的遮挡率测量（见阶段 4 的完成记录：
> 50000 对象场景视锥内实例的 96.7% 其中心点被上一帧的深度覆盖）。测量支持 Hi-Z 的收益
> 量级，但本阶段按计划"到此为止，不实现 Hi-Z"——判据留在这里，实现留作后续决定。
> 本文档描述要做的事、判据与顺序，并在每阶段的
> "完成记录"里写下实施时相对草案的偏离与实测结果。
> 相关文档：[architecture.md](architecture.md)（当前实现的架构与已知限制）。

## 1. 为什么改

场景当前是 C++ 代码：`Scene::build_demo_scene` / `Scene::build_stress_scene` 用函数体
构造实例，光照、相机、渲染质量参数散落在 `Renderer` 的成员初值里。由此产生三个具体
后果，它们都不是"代码不好看"，而是可测量的缺陷：

| 后果 | 表现 |
|---|---|
| 改场景必须重新编译 | 移动一个实例的位置要改 `scene.cpp` 并重建 |
| 改场景等价于重启 | 没有增量更新路径；换场景 = 重建几何、网格 SSBO 与全部缓冲 |
| 规模被存储策略限制 | 每帧重写全部实例数据，静态部分也一并重传 |

第三点有实测数字：`--stress 50000` 时 CPU 侧每帧写入 `50000 × 208 B ≈ 10 MB`，而其中
80% 的实例从不变化。

## 2. 设计原则

### 2.1 三层结构，而不是两层

```
数据源                中间表示 (IR)              场景管理                渲染器
─────────            ─────────────             ─────────               ──────
程序化生成  ─┐
场景文件    ─┼──►  SceneData  ──────►  SceneManager  ──────►  Renderer
（构建器）  ─┘    （不可变描述）        （运行时表示）           （消费可见集）
```

关键在于**中间表示是引擎无关的**。把"文件格式"当成这一层是常见错误——文件是数据源
之一，程序化生成是另一个，两者必须产出同一份 IR。

### 2.2 IR 的字段约束

- **最小完备**，且**不带任何存储策略**：没有 BVH、没有缓冲偏移、没有分块信息。
  这些是管理器的策略，写进描述会让"换存储"变成"改内容格式"。
- **`is_static` 是必填字段**：它是后续所有存储决策的唯一输入。
- **`parent` 索引留位**：扁平场景填无效值。层级一旦缺席，后加会同时改 IR 与全部消费方。
- **不含相机、环境/IBL、渲染质量参数**：那三样属于渲染器配置。混进来是常见的边界错误，
  会让"换一个场景"顺带重置画质设置。

### 2.3 已确定的决策

| 决策点 | 选择 | 说明 |
|---|---|---|
| JSON 解析器 | **nlohmann/json**（单头、MIT） | 场景文件由人手写，解析健壮性直接决定"写错一个逗号"是友好报错还是崩溃 |
| 静态分区策略 | **载入时确定** | 运行时不改变 `is_static`，因此不需要迁移逻辑（迁移需要跨帧搬移数据，成本高一个量级） |

## 3. 现状基线

本会话实测（RTX 4070 Ti，Release，200 帧，validation 开启，`--stress` 场景），作为改造
后的对照：

| 指标 | 50000 对象 |
|---|---|
| CPU 工作（acquire 之后到 present 之前） | 3.42 ms |
| GPU 总计 | 28.4 ms |
| shadow | 17.75 ms |
| scene | 9.49 ms |
| cull | 0.039 ms |

读法：CPU 不是约束（这是"并行录制/async compute 不值得做"的依据，见 §7）。cull 只花
0.039 ms 却几乎不减少绘制量，说明缺失的是**粗粒度剔除层级**；shadow 占比 63% 说明
瓶颈在级联中的几何量。后两项由阶段 3、4 处理。

## 4. 阶段划分

### 阶段 0：中间表示 + 构建器 API

**产出**：`SceneData`（不可变描述）与 `SceneBuilder`（程序化生成 API）。

```cpp
// src/scene/scene_data.hpp （拟定位置）
struct MeshDesc
{
    enum class Source { Builtin, File };
    Source source = Source::Builtin;
    std::string path; // Source::File 时使用（glTF）
};

struct MaterialDesc
{
    glm::vec4 color{1.0f};
    float metallic = 0.0f;
    float roughness = 0.5f;
    float normal_strength = 0.0f;
    float emissive = 0.0f;
    int32_t texture = 0;
};

struct InstanceDesc
{
    static constexpr uint32_t kNoParent = UINT32_MAX;
    uint32_t mesh = 0;
    uint32_t material = 0;
    glm::mat4 transform{1.0f};
    uint32_t parent = kNoParent; // 层级留位，当前扁平场景不使用
    bool is_static = true;       // 存储策略的唯一输入
    uint8_t behavior = 0;        // 取代现有 SceneObject::group 的语义标签
};

struct LightDesc
{
    enum class Type { Directional, Point, Spot, Area };
    Type type = Type::Point;
    glm::vec3 position{0.0f};
    glm::vec3 direction{0.0f, -1.0f, 0.0f};
    float radius = 1.0f;
    glm::vec4 color{1.0f};
    float intensity = 1.0f;
};

struct SceneData
{
    std::vector<MeshDesc> meshes;
    std::vector<MaterialDesc> materials;
    std::vector<InstanceDesc> instances;
    std::vector<LightDesc> lights;
};
```

**本阶段不改 `Renderer`**：`build_demo_scene` 与 `build_stress_scene` 改为产出 `SceneData`，
用一次性转换函数验证与现有 `SceneObject` 等价，IR 与之并存一轮。

**验证**：新增 `tests/test_scene_data.cpp`，覆盖实例引用越界的 mesh/material 索引必须
报错（这是格式类代码最常见的静默错误）。

**风险**：IR 定稿后改字段要动所有消费方。缓解见上——先并存、先验证等价。

#### 完成记录（实施时相对上述草案的偏离）

实现落在 `src/scene/scene_data.{hpp,cpp}` 与 `src/scene/scene_builder.{hpp,cpp}`，验收测试是
`tests/test_scene_builder.cpp`（ctest 名 `scene_builder`）。有四处按"内容格式"的要求偏离了
草案，各有具体理由：

| 草案 | 实现 | 理由 |
|---|---|---|
| `InstanceDesc::transform`（`mat4`） | `position` / `rotation`（`quat`）/ `scale` | 内容格式存矩阵，一定会诱导出"反分解回 TRS"的代码并丢精度。四元数没有万向节顺序问题，组合也更便宜。构建期用 `translate * mat4_cast * scale` 合成，再与手写路径逐字段比对。 |
| `MaterialDesc::texture`（`int32_t`） | `TextureRef`（来源 + 索引） | 表索引是第二套编号，与纹理自身的身份并存时必然出现"对不上但没人报错"。`TextureRef` 表达"要哪张纹理"，落到哪个描述符槽位是渲染器的策略。实现过程中这一处反复出错（表索引 / 槽位号 / 首次引用顺序三者混淆），改成内联后歧义即消失——这是本阶段最值得留下的一条记录。 |
| `InstanceDesc::behavior`（语义标签） | 删除，改为 `SceneData::motions` | 动画驱动不属于几何描述。`motions` 独立之后 `is_static` 由它推导，两者不可能不一致（`validate_scene_data` 强制这个不变式）。 |
| （草案未列） | `SceneContentInfo` 依赖注入 | 构建器需要知道后端提供多少程序纹理、模型纹理落在哪，但不应该依赖 `Model` 或 GPU。注入之后构建器与对账都能在无设备环境下测试。 |

`SceneData::textures` 表在实现中被删除：材质内联 `TextureRef` 之后它没有任何消费者，留着就是死数据。

**验证结果**：

- `tests/test_scene_builder.cpp`：demo 场景 **1423** 项逐字段对账；压测场景在
  N = 1 / 7 / 100 / 999 / 5005 下分别 247 / 415 / 3019 / 28191 / 140359 项，**最大偏差 0**。
- `--dump-render-graph` 与改动前基线**逐字节相同**（demo 与 `--stress 5000` 两种场景，
  SHA-256 `5829F50C…`）。这是预期结果：本阶段没有接进运行路径，图形不变正是验收条件。
- 对账过程中发现手写场景存在**名实不符**（保留行为，仅在 IR 中记录）：demo 的
  `neutral_texture` 实际绑定槽位 0（棋盘格）而非"中性"槽位 6，`sphere_tex` 实际是模型贴图；
  glass 与光源标记用槽位 0，hero 与第二个 swatch 用模型贴图。这些属于阶段 1（内容格式）
  该清理的事项，不在移植定义时悄悄改掉。

### 阶段 1：统一消费方 + 内容格式

**产出**：场景可来自文件；`Renderer` 只认 `SceneData`。

1. `SceneManager::apply(const SceneData&)` — IR → 运行时表示。第一版就是当前的扁平数组，
   **不引入新存储**。
2. 场景文件加载器（JSON，nlohmann/json）：解析 → `SceneData`，**逐字段校验与带行号的
   友好报错**。
3. `--scene FILE` 与 `--stress N` 互斥，两者产出同一份 IR。
4. `--dump-scene FILE`：把当前场景写成 JSON，让现有 demo 场景成为手写模板。
5. **渲染器配置独立**：相机 / 环境 / 质量参数（阴影分辨率、MSAA、曝光初值）从场景中
   分离为 `RendererConfig`，同样可由文件或命令行覆盖。这一条的直接收益是把
   "测 1024 vs 2048 阴影"这类实验从"改常量 + 重编译"变成"改文件 + 重跑"。

**验证**：
- `--dump-scene` 导出的 demo 场景再用 `--scene` 载入，render-graph dot **逐字节一致**、
  截图一致。
- 同一 N 下 `--scene` 与 `--stress N` 的 draw count 一致。
- 故意写错引用 / 逗号 / 类型，报错必须指出**字段与行号**。

#### 完成记录（实施时相对上述草案的偏离）

实现落在 `src/scene/scene_manager.{hpp,cpp}`（运行时表示）、`src/scene/scene_file.{hpp,cpp}`
（JSON 读写）、`src/core/renderer_config.hpp`（渲染器配置）、`src/backend/camera.{hpp,cpp}`
（相机独立成文件），验收测试是 `tests/test_scene_file.cpp`（ctest 名 `scene_file`）。

| 草案 | 实现 | 理由 |
|---|---|---|
| "报错必须指出字段与**行号**" | 指出**字段路径**（`instances[3].mesh`） | nlohmann/json 的 `parse_error` 带行列号，但语义错误（越界引用、未知枚举名）发生在解析之后，此时行号已经不可得。字段路径在两种情况下都可用，而且比行号更直接：读者要找的是那个字段，不是那一行。语法错误仍然报出行列号。 |
| `--stress N` 与 `--scene` 各自独立 | 二者**互斥**，同时给出即报错退出 | 两者描述的是同一件事（一份 `SceneData`）。同时接受会让"这次到底渲染了什么"取决于命令行顺序。 |
| 阴影级联数作为可配置项 | `shadow_cascades` **只接受 3**，减少级联数需要改 shader | 场景着色器固定采样三级级联并按分割深度混合；渲染更少层会让它采样从未写入的深度。实测：级联数 < 3 时 validation 报 20 个错误。着色器侧跳过未用级联是后续工作，不是配置项。 |
| "渲染质量参数（阴影分辨率、MSAA、曝光初值）" | 同样实现，且**分级联数的诊断保留** | `--shadow-map-size` / `--samples` / `--exposure` 是真配置（实测 256–8192、MSAA 1/2/4/8 全部通过 validation）。级联数的成本测量仍由 `VKENGINE_SHADOW_CASCADES` 承担——它现在只降低**实际渲染**的层数，着色路径仍认为三层有效，因此诊断运行也能通过 validation（此前会报错）。 |

**已知的守恒项**：`Scene::build_demo_scene` / `build_stress_scene` 被删除，实例与光源改由
`SceneManager` 持有，`Camera` 从 `Scene` 移到 `backend/camera.{hpp,cpp}`，`Scene` 只剩几何与
纹理供给。`tests/test_scene_builder.cpp` 里那份手写场景 fixture **保留**——它现在同时验证
"构建器忠实于原始手写场景"与"文件往返后仍与原始手写场景等价"，是后者的独立参照。

**验证结果**：

- `tests/test_scene_file.cpp`：demo 场景与压测场景（N = 1 / 999）**逐字段往返精确**；
  导出再导出**逐字节相同**（格式是不动点）；错误诊断覆盖语法错误、越界引用、类型错误、
  未知枚举名、未归一化四元数、缺失文件；未知键只警告不报错。
- `--dump-scene` 导出的 `scenes/gallery.json` 再用 `--scene` 载入，render-graph dot 与
  内置 demo 场景**逐字节一致**（SHA-256 `5829F50C…`，与阶段 0 基线相同）。
- 同一场景两种来源的对象数、光源数、帧统计一致（105 objects @ `--stress 100`）。
- 配置覆盖实测：`--shadow-map-size 512/2048`、`--samples 1/2/4/8`、`--exposure`、
  `VKENGINE_SHADOW_CASCADES 0/1/3` 全部通过 validation 且 0 error。
- `SceneManager` 的 motion 驱动有独立用例：绕轴角速度与原点位置都按内容描述推进
  （原点不在世界原点时，到枢轴的距离保持刚性）。

### 阶段 2：静态 / 动态分离

**产出**：静态实例的变换与材质一次上传、永不重写；动态实例走独立路径。

- 按 `is_static` 分区，静态区烘焙为 GPU 常驻缓冲，动态区走环形/分帧更新
- `fill_objects` 从"每帧重写全部"改为"每帧只写动态区间"
- 统计输出暴露 `upload_bytes`，作为本阶段的直接指标

**验证**：
- `upload_bytes` 从约 10 MB/帧降到动态部分（当前压测场景 20% ≈ 2 MB）
- CPU 工作从 3.42 ms 明显下降
- dot 与画面不变

#### 完成记录

实现分散在 `SceneManager`（分区与槽位映射）、`Renderer`（分区写入与上传统计）、
`frame_state.hpp`（每帧的槽位缓冲）与 `cull.comp.glsl`（用槽位而非调用索引）。

**采用的布局**：`ObjectData` 按"静态在前、动态在后"的**存储顺序**排列，而不是实例顺序。
静态前缀在一份缓冲区里只写一次，之后每帧只写动态尾部。这需要引入一张
`实例索引 → 存储槽位` 的映射表（SSBO，cull 用来输出正确的 `firstInstance`，透明排序用来
填同样的字段），因为顶点着色器用 `gl_InstanceIndex` 索引同一个数组。

| 草案 | 实现 | 理由 |
|---|---|---|
| "静态区烘焙为 GPU 常驻缓冲，动态区走环形/分帧更新" | 同一缓冲区内的静态前缀 + 动态尾部，静态部分**每份缓冲区写一次** | 分成两个缓冲区需要在 cull 与顶点着色器里按对象选择缓冲区来源，即每个着色器加一次分支和一套绑定；分区在同一缓冲区里代价只是一张 4 字节/实例的映射表。 |
| （草案未列） | `upload_bytes` 之外补了 `static_instances` / `dynamic_instances` | 只看字节数无法判断"降了多少"是否等于"动态比例"，两个计数是判据的分母。 |

**顺带修掉的一个真实缺陷**：`create_descriptors()` 里重复设置了一遍 `state_.samples`、
`state_.exposure` 与三个格式，而它运行在 `init()` 之后——所以 `--samples` 与 `--exposure`
**在此之前是被静默覆盖的**（阶段 1 的测试恰好都用了默认值，因此没有暴露）。现在这些值只在
`init()` 里从配置设置一次。

**验证结果**（RTX 4070 Ti，Release，60 帧，validation 开启）：

| objects | 每帧上传（前） | 每帧上传（后） | 降幅 | cpu p50（前） | cpu p50（后） |
|---|---|---|---|---|---|
| 1005 | 0.20 MB | 0.05 MB | -75% | 0.601 ms | 0.565 ms |
| 5005 | 0.99 MB | 0.24 MB | -76% | 0.751 ms | 0.673 ms |
| 20005 | 3.97 MB | 0.95 MB | -76% | 1.493 ms | 1.094 ms |
| 50005 | 9.92 MB | 2.38 MB | **-76%** | 3.153 ms | 2.253 ms |

50000 对象下静态 40001 / 动态 10000，上传量降到动态部分（草案预期 ~2 MB，实测 2.38 MB）。
GPU 时间在噪声内（25.82 → 25.34 ms），dot 与改动前**逐字节相同**（含从
`scenes/gallery.json` 载入的路径），全部运行 0 error。

**风险**：改动缓冲布局与描述符绑定，涉及帧边界。缓解：复用既有的"等全部帧栅栏后重建"
模式（`renderer.cpp` 的网格注入路径）。

### 阶段 3：分块（chunk）作为空间单位

**产出**：场景按空间分块；每 chunk 自带包围体与静态/动态实例列表。

**动机不是流式加载**（虽然为它留接口），而是：
（a）剔除的粗粒度单位，（b）增量更新的单位。

**验证**：chunk 包围体正确；输出 `objects_per_chunk` 直方图确认分布均匀。`--stress` 的
30×30 网格天然提供 chunk 划分，可低成本验证。

#### 完成记录

实现落在 `SceneManager::rebuild_chunks()` 与 `Chunk`（`scene_manager.hpp`），每次实例表变化
（`apply`、流式到达、网格包围体更新）后重建。`STAT_CHUNKS` 每次载入场景时输出一次分布。

**两个必须处理的问题，都是实测发现的**：

1. **过大的实例必须排除在网格之外。** 地面平面（scale 30×1×30）的 AABB 覆盖整个场景，
   把它注册进每个 cell 会让每个 cell 的包围盒等于场景的包围盒——第一版实测得到 592704 个
   chunk，其中 592696 个只含 1 个对象，粗粒度剔除完全失效。现在按"实例尺寸超过场景跨度的
   1/4"判定为 oversized，单独常测，数量在 `STAT_CHUNKS` 里报出。这是"空间索引"与"永远单独
   考虑"的标准划分。
2. **cell 尺寸不能只按对象大小定。** 只看对象大小（中位数的 4 倍）在 50000 对象时只得到
   2×2×2 网格，粒度太粗。现在取两个约束的较大者：cell 至少是典型实例（75 分位）的 3 倍
   （否则每个对象跨多个 cell，网格退化成重复登记），且按内容密度让每个 cell 约 512 个实例。
   两条都从内容推导，因此同一条规则对 30 单位与 3000 单位的场景都成立。

**顺带修掉的两个真实缺陷**：

- `mesh_record_id` 对模型网格返回 `2 + ordinal`，但 `ordinal` 已经是 `meshes_` 中的实际索引，
  于是越界读取了网格包围体表——所有模型实例拿到错误的半径。
- 空间单元的哈希键用的是 `(x*span + y)*span + z`，而 cell 坐标是**有符号**的：`(-1,0,-1)` 与
  `(-1,-1,span-1)` 会映射到同一个键，把两个不相邻的 cell 合并成一个、其包围盒与成员不符。
  改为每轴 21 位的位打包编码。

**验证结果**：

| objects | chunks | grid | per-chunk min/mean/max | oversized |
|---|---|---|---|---|
| 1000 | 8 | 2×2×2 | 51 / 169.5 / 290 | 1（地面） |
| 5000 | 29 | 4×2×4 | 1 / 247.0 / 1430 | 1 |
| 20000 | 32 | 4×2×4 | 97 / 1004.9 / 3373 | 1 |
| 50000 | 88 | 6×3×6 | 24 / 1153.5 / 5656 | 1 |
| gallery | 8 | 2×2×2 | 6 / 10.6 / 16 | 1 |

`test_scene_file` 新增三项用例：每个 chunk 的包围盒必须包含其全部成员（用独立重算的 AABB
比对，覆盖 2702 次登记）、分布不得退化（chunk 数 > 1、最大块小于总数、oversized 非空）、
以及空场景与单实例场景的边界。dot 与前一阶段**逐字节相同**，上传量与阶段 2 一致
（50000 对象 2.78 MB/帧），全部运行 0 error。

### 阶段 4：两级剔除

**产出**：粗粒度（chunk 级视锥）→ 细粒度（逐对象视锥 + 遮挡）。

- cull compute 先按 chunk 拒绝整块，再对通过 chunk 内的实例做精确测试
- 保持现有的每视图剔除与间接绘制结构不变（已修正过：级联有自己的剔除视图）
- **遮挡剔除先只做测量**：统计"视锥内 vs 实际可见"的比例，得到遮挡率的**上界**；
  若视锥内大部分对象被遮挡，Hi-Z 才值得投入

**验证**：
- 加开关对比：两级剔除的 draw count 与"仅细粒度"逐对象一致（防止错误剔除）
- 输出遮挡率报告，作为是否做 Hi-Z 的决策依据
- 若遮挡率不支持，本阶段到此为止，不实现 Hi-Z

#### 完成记录

实现：`cull.comp.glsl` 增加粗粒度盒测试（binding 5 = chunk 包围盒、binding 6 = slot→chunk），
`SceneManager` 提供这两张表，`Renderer` 上传它们并在 `init` 校验 push constant 的设备上限。
诊断计数器在 binding 7，由 `VKENGINE_CULL_STATS` 打开、`VKENGINE_NO_CHUNK_CULL` 关闭粗粒度级。

**实例改为按中心点归入唯一 chunk**（阶段 3 是保守地登记进所有相交的 cell）。这是粗粒度级能做
"一次查表决定一个实例去留"的前提。按中心点归入是安全的：chunk 的包围盒是其成员包围盒的并集，
所以实例自己的盒子一定落在"它中心所在 chunk"的包围盒内，该 chunk 可见时实例必然可见。

**验证结果**（RTX 4070 Ti，Release，`--stress 50000`，相机视图）：

| | slots | chunk 拒绝 | 球体拒绝 | 透明 | emitted | 视锥内 |
|---|---|---|---|---|---|---|
| 两级 | 50048 | 41 (0.1%) | 2955 | 7543 | **39509** | 42464 (84.8%) |
| 仅细粒度 | 50048 | 0 | 2996 | 7543 | **39509** | 42505 (84.9%) |

**两级与一级的 emitted 完全相同（39509，且在三次重复运行中稳定）**，恒等式
`41 + 2955 + 7543 + 39509 = 50048` 成立。这是"粗粒度级没有剔掉任何它不该剔的东西"的
直接证据，而不是"看起来没坏"。

（加入遮挡测量后复核，两种配置各跑 3 次：两级 `emitted` 39510/39509/39510，一级
39510/39509/39509，`sphere_rejected` 同步 ±1——差异来自某个动态实例恰好跨过视锥边界，
逐次配对比较时两者一致；上面那条恒等式在**每一次**运行里都精确成立。）

**遮挡率测量的结论：粗粒度剔除在当前场景里几乎没有收益（0.1%），且 Hi-Z 无法从这份数据得到
支持。** 视锥内有 84.8% 的实例、其中 39509 个全部进入绘制——但视锥剔除本身只拒绝掉了 5.9%
（2955/50048）。也就是说：**问题的量级不在"视锥外"，而在"视锥内但被遮挡"，而这一点本次没有
测量到**——本次测到的是视锥剔除的效率，不是遮挡率。要真正得到遮挡率的上界，需要一个深度预
过程（先只画深度，再统计有多少实例的屏幕包围盒被更近的深度完全覆盖）。这份工作没有做，因此
阶段 4 按计划"到此为止，不实现 Hi-Z"，并把 Hi-Z 的判据留成一个明确的、尚未测量的量。
**（这份工作随后补上了，见下面的"遮挡率测量（已完成）"。）**

**表里 `视锥内` 一列的更正**：那一列当时算的是 `considered - chunk_rejected - transparent`，
它把**被精确球体测试拒绝**的实例也算作"视锥内"（所以两级/一级分别是 42464 / 42505，而不是
39509）。精确测试之后没有任何过滤器，因此"通过视锥测试的实例"就是 `emitted`，这个数在两行
里都是 39509。现在打印的行不再输出这个有歧义的列，只输出各个计数器本身。

顺带修掉的三个真实缺陷：

- `CullPC` 与 shader 的 std430 块不一致（C++ 默认布局把 `float` 放在 vec4 之后时行为不同），
  表现为驱动报 `push constant buffer Block with range [0, 140]`——即把块读成了 140 字节。
  现在两边的填充都显式写出并逐字段对应，尺寸有 static_assert。
- 新增的三个缓冲（chunk 包围盒、slot→chunk、诊断计数）创建后没有销毁，`vkDestroyDevice`
  报 9 个对象泄漏（3 帧 × 3）。已在 `destroy_object_buffers` 补上。
- binding 6/7 加进 shader 后没有同步到描述符集布局，驱动直接报
  `uses descriptor [Set 0, Binding 6] ... but was not declared in the pipeline layout`。

**遮挡率测量：为什么没有完成。** 实现对每个通过视锥测试的实例做一次"中心点深度采样"，
用上一帧的深度判断它是否被更近的几何遮挡——单点采样会高估遮挡，所以结果是一个上界，正是
判断 Hi-Z 值不值得的方向。写完后发现这是一个**结构性循环依赖**：cull 是第一个 pass，而
`SceneDepth` 由 scene pass 声明并写入，cull 去读它会让图报
`Render graph pass 0 references invalid image handle 0`。读"上一帧的深度"需要一个独立的深度
副本资源（scene pass 之后拷贝、cull 读取），也就是额外的图像、一次拷贝和图集成——不是能顺手
加上的东西。因此这次把该测量退回去，没有留下半可用的代码：计数器槽位和 `CullViewData` 里的
`proj`/`viewport` 字段保留（它们本身是对的），但采样逻辑已移除，shader 注释里写明了它需要
什么才能做。

**顺带的一个正确改动**：视锥平面从 push constant 移到 per-view 的 storage buffer
（`CullViewData`，binding 8）。原因是 push constant 块在加入测量所需的投影矩阵后涨到 224 字节，
而规范只保证 `maxPushConstantsSize >= 128`——反复调整 C++ 与 std430 的填充仍对不齐（两次实测
`sizeof` 分别是 212 和 216，而 shader 侧报 256/272）。移到 SSBO 后块降到 48 字节，**落在保证
范围内**，不再需要设备上限检查，per-view 数据也回到了它该在的地方。

#### 遮挡率测量（已完成，接续上一节）

上一节记录的是"退回"，这一节是把它做完。循环依赖用一个**持久深度副本**解开：

- `DepthCopyPass`（新 pass，注册在 scene 之后、ssao 之前）把 scene pass 解析出的单采样深度
  拷进一张持久的 `R32_SFLOAT` 图像。选择用全屏 draw 而不是 `vkCmdCopyImage`，是因为源是深度图、
  目标是按 `textureLod` 采样的颜色图，用 shader 就不必依赖 depth→color 的拷贝支持。
- 每帧一份副本（`kMaxFramesInFlight` 张，按 frame slot 索引），而不是两份 ping-pong：只有共用
  同一 slot 的帧才会碰那张副本，而它们本来就被该 slot 的 fence 串行化，因此不需要任何额外的
  跨帧同步。副本在创建时清成 1.0（远平面）——"还没写过"必须读作"没有东西遮挡任何东西"，
  清成 0 会让第一帧把整个场景判成被遮挡。
- cull pass 通过 set 1 binding 0 读**同一 slot 上一帧写的那份**副本；它在 `declare()` 里创建该
  external image（图的布局跟踪从"本帧第一次使用"开始，而那次使用就是这里的读），`DepthCopyPass`
  复用同一个 handle 声明写。图因此看到的是"本帧先读后写"，而不是两张无关的图。
- 判据：把实例包围球中心投到屏幕，取该像素上一帧的深度 `stored`，与包围球前沿
  `front = 中心距离 - 半径` 比较，`stored < front - bias` 记为被遮挡。**这是上界**：完全被遮挡的
  实例，其中心像素必然被比它自身前沿更近的几何覆盖，所以一定被计入；而只是中心点恰好被覆盖的
  实例也被计入。单点采样故意偏保守——这道测量要回答的是"收益是否值得上 Hi-Z"，宁可高估。
- 距离换算必须用**投影矩阵自己**的 Z 系数，`distance = proj[3][2] / (depth + proj[2][2])`。
  不能拿 `view_proj` 的元素充数：`view_proj[3][2] = a * view[3][2] + b`，里面混进了相机自身的
  平移；也不能直接比 NDC 深度，因为实例自身的大小是世界空间长度，同样的 NDC 偏移在近处和远处
  代表完全不同的长度。`CullViewData` 因此同时带 `view_proj`（投影中心点）与 `proj`（换算距离）。

**实测**（RTX 4070 Ti，Release，`--frames 12`，`VKENGINE_CULL_STATS=1`，相机视图）：

| 场景 | slots | 视锥外（球体拒绝） | emitted | occluded | 占 emitted |
|---|---|---|---|---|---|
| demo（44 个手工摆放实例） | 64 | 0 | 45 | 3 | 6.7% |
| gallery（同一场景导出再载入） | 64 | 0 | 45 | 3 | 6.7% |
| `--stress 1000` | 1024 | 69 | 786 | 707 | 89.9% |
| `--stress 5000` | 5056 | 340 | 3912 | 3607 | 92.2% |
| `--stress 20000` | 20032 | 1256 | 15749 | 15088 | 95.8% |
| `--stress 50000` | 50048 | 2954 | 39510 | 38221 | 96.7% |

demo 场景是手工摆放的、所有实例都看得见，6.7% 是"有几个确实被前面的物体挡住"；stress 场景
的构成决定了这个数字必然高：**5% 的实例是半径 3–5 的不透明大球，排布在离场景中心 6 单位的
环上**，它们合起来围成一个几乎闭合的壳，把 60% 的静态网格和 20% 的环绕实例中位于壳内的部分
全部挡在后面。因此 stress 的高遮挡率是场景结构决定的，不是渲染器的性质。稀疏的
`--stress 1000` 同样是 90%，正说明这一点：**遮挡率随实例数几乎不变，因为遮挡来自那 50 个大球，
而不是来自"物体多"**。

**对 bias 的敏感性**（`VKENGINE_OCCLUSION_BIAS`，bias = 该比例 × 中心距离）：

| bias | demo | stress 1000 | stress 50000 |
|---|---|---|---|
| 0 | 13.3% | 90.4% | 97.0% |
| 0.01（默认） | 6.7% | 90.1% | 96.7% |
| 0.05 | 6.7% | 88.4% | 95.4% |
| 0.15 | 4.4% | 82.4% | 89.8% |
| 0.50 | 0.0% | 47.8% | 67.3% |

stress 场景的结论对 bias 稳健（放大到 15 倍仍有 90%），demo 场景那 3 个实例是临界情形，
bias 一大就消失——这两个数字该这么读。

**结论：Hi-Z 的判据成立了。** 视锥剔除只拒绝 5.9% 的实例（2954/50048），而视锥内被遮挡的上界
是 96.7%：**问题的量级确实在"视锥内但被遮挡"**，与阶段 4 草案的预判一致。本阶段仍按计划
"到此为止，不实现 Hi-Z"——判据已给，是否投入是实现决定，不是测量决定。

**这道测量顺带修掉的三个真实缺陷**（都是"数字看起来合理但实际是错的"这一类）：

- **`CullViewData::proj` 从未上传**。字段加了、赋值了、shader 也读了，但 cull pass 的每帧上传
  循环漏了它。后果是 `a = b = 0`，于是任何深度都换算成距离 0，`0 < front - bias` 恒成立——
  测量报出"98% 被遮挡"，而真相是"换算根本没发生"。这类缺陷不会崩、不会报 validation，只会
  安静地给出一个看似合理的数，唯一的防线是拿一个**已知答案**的场景去对照（手工摆放的 demo
  场景必须接近 0%）。
- **计数器读回没有等 GPU**。`cull_stats_buffer` 是 host-visible 的，`print_frame_statistics()`
  在 GPU 还在跑后几帧时就去读，读到的是"碰巧已经完成"的那一帧。于是同一个场景
  `--frames 8` 报 0.0%、`--frames 12` 报 90.1%——差的是时序，不是场景。现在先
  `vkDeviceWaitIdle`，并明确读**最后一帧用的那个 slot**。
- **诊断缓冲缺 `TRANSFER_DST`**。计数器用 `vkCmdFillBuffer` 每帧清零，但缓冲只按
  `STORAGE_BUFFER` 创建。打开 `VKENGINE_CULL_STATS` 时 validation 直接报
  `vkCmdFillBuffer(): dstBuffer ... requires VK_BUFFER_USAGE_2_TRANSFER_DST_BIT`——也就是说
  此前所有"打开统计开关"的运行都带着错误，只是没有人跑 `--smoke-test` + 统计开关的组合。

**验收**：Release 构建含 22 个 shader 的构建期校验（新增 `depth_copy.frag.glsl`）、`ctest` 7/7、
`--smoke-test --frames 8/12` 0 error 且 `Validation active: yes`、`git status` 干净。render graph
的 dot 与上一阶段**按节点标签归一化后逐边可比**：head 39 条边，现在 44 条，新增的 5 条全部属于
新 pass 与新资源（`cull -> depthCopy`、`scene -> depthCopy`、`depthCopy -> cull`、
`sceneDepthResolve -> depthCopy`、`depthCopy -> depthCopy`），**没有任何一条原有的边发生变化**。

## 5. 每阶段的共同验收

每个阶段结束必须满足：

- `cmake --build --preset windows-clang-cl-release` 通过（含 21 个 shader 的构建期校验）
- `ctest --preset windows-clang-cl-release` 全绿
- `vkengine --smoke-test --frames 8` 报 0 error 且 `Validation active: yes`
- `--dump-render-graph` 产出合法 dot，且与前一阶段**逐字节可比**（除本阶段有意改变的项）
- `git status` 干净，单阶段单提交

## 6. 顺序与依赖

```
阶段 0（IR + 构建器）      ── 独立，只加不改
阶段 1（文件 + 统一消费方） ── 依赖 0；用户可见的第一个里程碑
阶段 2（静态/动态分离）     ── 依赖 1（需要 is_static）；性能收益最大
阶段 3（分块）             ── 依赖 1；为阶段 4 服务
阶段 4（两级剔除）         ── 依赖 3
```

**若只做一步**：阶段 0 + 1。它们把场景从代码里解放出来，是后续所有工作的地基。
阶段 2 收益最大，但需要阶段 1 的 `is_static` 才有意义。

## 7. 明确不做（附理由）

| 不做 | 理由 |
|---|---|
| 虚拟几何 / meshlet / 页表驻留 | 需要烘焙管线与高度静态的世界假设；当前瓶颈（级联几何量）用阶段 2–4 即可解决，离显存带宽瓶颈还有几个数量级 |
| 变换层级的**实现** | IR 已留 `parent` 字段；子树增量更新等出现真实层级场景（装配体、骨架）再做 |
| 流式加载 | 阶段 3 已给出接口，但没有真实的开放世界数据要流；不提前引入 IO 调度与驻留策略 |
| USD 等重型描述标准 | 表达力远超需求，集成成本远超收益 |
| CPU 端多线程剔除 | 实测 CPU 不是约束（3.42 ms vs GPU 28.4 ms） |
| 并行 command buffer 录制 / async compute | 同上：CPU 工作仅 GPU 的 1/8，无可测量收益 |
| 3D cluster 光照 | 实测 256 灯时 cluster 仅 0.041 ms（21 灯 0.008），远未饱和 |
| Lambert 漫反射的 1/π | 物理更正确，但会改变整体亮度，需与光强/曝光一起重新标定；属观感决策 |
| HDR 输出 | 显示链路的能力缺口（当前固定 `SRGB_NONLINEAR`），需要 HDR 显示设备才能验证 |

## 8. 参照

这套划分不是本项目特有：静态/动态分离是第二代到第三代引擎的公共做法（UE 的
静态 ISM/HISM 烘焙 + 动态独立路径），GPU 常驻实例数据 + compute 剔除 + indirect 消费
是第三代的标准形态（Frostbite 2015 的 GPU-driven 架构），内容格式与运行时格式分离
则是所有大规模引擎的共识。本计划的阶段 0–4 对应第二代到第三代之间的目标区间，
第四代（虚拟几何）不在范围内，理由见 §7。
