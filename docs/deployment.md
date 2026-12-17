# Static51 部署与复测

环境：两张 Ascend 910B4-1，x86-64，TP=2，W4A16，BF16 激活。定制镜像报告 torch 2.10.0+cpu、torch-npu 2.10.0.post4、vLLM 0.30.0.dev0、vLLM Ascend 0.27.1；版本号未包含本地改动。核编译使用 CANN 9.2.0-beta.2。每卡 256 个常驻专家，临时槽 0；这是模型自己的专家分区逻辑。单并发，最大上下文 262144，KV 缓存 3758096384 字节，chunked prefill 2048，图捕获批大小为 1。

### 1. 获取或核对本地依赖

使用自己有权使用的模型和运行时。详见 [镜像与九个文件的 SHA256](../deploy/image.json)。已有生产镜像可直接看下一步。若已有定制 Seq45 基础镜像和相同构建产物，将 tap.o、fan24.o、candidate.o、candidate.json 放在独立目录，执行：

```bash
python3 deploy/pack.py --artifacts /path/to/artifacts
python3 deploy/pack.py --artifacts /path/to/artifacts --build
```

第一行只核对五个 Python 文件及四个产物。第二行用本地基础镜像构建，镜像 ID 可能因构建元数据不同而变化。启动器固定使用生产 ID；自行构建的变体需要独立核对、在隔离环境验收并显式更新本地配置。仓库没有完整的 Seq45 构建链。

src 中的主机归约、路由及绑定供已有运行时移植参考。tap.cpp、fan.cpp 都使用 Ascend C 单独编译、分别以 5 和 24 个 AIV 核执行；不要把两者链接成同一入口。残差补丁基于修改过的 ops-transformer 源树，顺序为 channel.patch → fuse.patch → eight.patch，使用 ascend910b 目标。需要配套的算子注册、二进制、tiling 描述以及 /opt/lock_ple_pages.py。不要把 host-staged 开关当作标准 HCCL 的通用功能。

### 2. 检查模型与启动计划

```bash
python3 -m pip install numpy
python3 deploy/verify_scales.py /models/Qwen3.8-Flash-Next-W4A16
python3 deploy/run.py --model /models/Qwen3.8-Flash-Next-W4A16 --state /var/tmp/static51-test
```

验证器只读 96 个专家分片中的 BF16 比例数据，检查 48 层形状、摘要及有符号 W4 乘积。它不验证整个模型。默认打印两条 Docker 命令；只有显式增加 --start 才会启动。需新建的状态目录、空闲的两张卡、可用的主机内存以及匹配的驱动路径。PLE 和模型容器的内存上限分别为 54 和 134 GiB。与实测主机一样，工作容器使用 privileged、host IPC 和 host 网络，只在隔离的可信机器上运行；API 监听 127.0.0.1:18011。脚本不安装系统服务，不替换已有容器。

### 3. 启动、验证、回退

```bash
python3 deploy/run.py --model /models/Qwen3.8-Flash-Next-W4A16 --state /var/tmp/static51-test --start
curl -fsS http://127.0.0.1:18011/health
python3 bench.py
docker logs static51-tp2 2>&1 | grep -E 'STATIC51_SITE|GRID50_SITE|TAP50_SITE' | sort -u
```

短、中、长输入比较输出 ID、文本与 logprob，检查前缀缓存隔离和排队请求。两卡分别核对每种标记的 36 个唯一层，检查 SEQ45、ACK45 与融合残差是否生效。线上参考以 128 步长输出复核。缺少标记时先定位回退路径。测试结束后只停止本次创建的实例：

```bash
docker stop static51-tp2
docker stop static51-ple
```

使用自己保存的基线容器恢复原服务。启动器不会删除数据或自动切换生产流量。
