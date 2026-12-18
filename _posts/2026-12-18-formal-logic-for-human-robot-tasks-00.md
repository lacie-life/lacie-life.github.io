---
title: "Formal Logic for Human–Robot Tasks 00 — Bếp thí nghiệm, survey và lộ trình"
date: 2026-12-18 09:00:00 +0700
categories: [Robotics]
tags: [Formal Logic, Temporal Logic, Human-Robot Interaction, Language Grounding, Isaac Sim]
description: "Lộ trình 16 bài từ sinh và kiểm chứng đặc tả đến grounding và phối hợp người–robot. Cách cài môi trường TIAGo++ trên Isaac Sim 5.0, xem qua WebRTC và chạy Lab 01 bằng Python."
img_path: /assets/img/post_assest/formal-logic-human-robot-tasks/
image:
  path: /assets/img/post_assest/formal-logic-human-robot-tasks/02-kitchen-room-layout.webp
  alt: "Robot TIAGo++ hai tay trên đế bánh xe, quầy bếp và avatar người trong Isaac Sim"
math: true
mermaid: true
render_with_liquid: false
---

> “Lấy hai quả cam. Tôi sẽ đặt tô lên quầy. Chờ tôi lùi ra rồi mới đặt cam vào tô.”

Một công thức đúng cú pháp vẫn có thể cho robot đặt cam khi người đang đứng ở quầy. Muốn kiểm tra câu lệnh này, hệ thống phải biết **tô nào**, **ai làm bước nào**, **đế đã dừng chưa**, và **robot đã quan sát thấy người lùi ra chưa**. Nếu người dùng đổi sang tô khác khi robot đã gắp cam, đặc tả mới còn phải tính đến việc robot đang cầm quả nào.

Series dùng một bếp mô phỏng để học từng phần của bài toán. Người đọc có thể bắt đầu với Python 3.10 và các vết ngắn, rồi mới dùng GPU để chạy robot. [Repo companion](https://github.com/lacie-life/formal-logic-for-robotics), [Lab 01](https://github.com/lacie-life/formal-logic-for-robotics/tree/d8bcf0b28417f019f97e21fe9c5a4dd452d8b4a8/labs/01-task-model).

- [Bếp thí nghiệm và hai demo](#bep-thi-nghiem)
- [Chạy Lab 01 bằng Python](#lab-01)
- [Cài Isaac Sim headless và WebRTC](#cai-dat)
- [Survey và lộ trình 16 bài](#lo-trinh)

## Bếp thí nghiệm và hai demo {#bep-thi-nghiem}

TIAGo++ có một đế bánh xe và hai tay gắn trên cùng thân. Trong scene hiện tại, **ô xanh lá** là điểm đỗ trước chỗ lấy nguyên liệu, **ô xanh dương** là điểm đỗ trước khu sơ chế. Cam và tô nằm **trên mặt quầy**. Các ô màu chỉ vị trí đế dừng. Avatar đơn giản đánh dấu chỗ người đứng trong bếp. [Nguồn scene bếp Lightwheel](https://lightwheelai.github.io/leisaac/docs/getting_started/installation/), [Model TIAGo++ của AIS Bonn](https://github.com/AIS-Bonn/tiago_isaac).

![Góc nhìn từ trên xuống với hai ô đỗ trên sàn, TIAGo++ và avatar](01-kitchen-top-view.webp)
{: width="1800" height="1125" }

*Ảnh từ trên xuống. Robot đang ở ô xanh lá. Mặt quầy chạy dọc phía trên ảnh.*

![Mặt bằng theo tọa độ USD với thước một mét và nhãn cho hai ô đỗ](04-kitchen-floor-plan.webp)
{: width="1800" height="1080" }

![Cận cảnh các quả cam, tô và mặt quầy trước TIAGo++](03-human-robot-workcell.webp)
{: width="1800" height="1125" }

**Phần đã chạy.** Trên Isaac Sim 5.0.0, TIAGo++ đi từ điểm đỗ lấy nguyên liệu đến điểm đỗ sơ chế, cử động lần lượt từng tay rồi chạy về. Log xác nhận cả ba phép kiểm gồm đế, tay trái và tay phải. Máy Windows kết nối được tới cổng tín hiệu WebRTC qua Tailscale. Lab 01 là chương trình Python độc lập với simulator và có năm test đã chạy đạt. Các lượt gắp trái cây, đối thoại với avatar và cập nhật đặc tả đang là mục tiêu của series.

| Demo dự kiến | Giữ nguyên đặc tả | Sửa đặc tả giữa chừng |
| --- | --- | --- |
| **A. Người giao việc, robot thực hiện** | Người dùng yêu cầu đặt hai quả cam vào tô. Robot di chuyển đến quầy, dừng và thực hiện lần lượt. | Sau khi quả đầu đã được đặt, người dùng đổi quả thứ hai thành táo. Robot giữ nguyên lịch sử đã thực hiện và kiểm phần kế hoạch còn lại. |
| **B. Người và robot cùng làm** | Người đặt tô rồi lùi ra. Robot đợi quan sát thấy tô sẵn sàng và vùng thao tác đã trống rồi mới đặt cam. | Người chuyển **cùng một tô** sang chỗ khác thì hệ thống cập nhật pose và lập lại đường đi. Đổi **sang tô khác** là thay đổi đích của nhiệm vụ, cần một phiên bản đặc tả mới. |

Ở demo B, câu “xong rồi” là một sự kiện trong hội thoại. Tô vào đúng vị trí và người rời vùng thao tác là hai dữ kiện của scene. Lab và demo giữ ba dữ kiện đó riêng để có thể giải thích quyết định chờ.

```mermaid
flowchart LR
  A["Câu lệnh và hội thoại"] --> B["Sinh cây đặc tả AST"]
  B --> C["Kiểm tra cú pháp, kiểu và logic"]
  C --> D["Grounding thực thể trong scene"]
  D --> E["Lập và kiểm tra kế hoạch"]
  E --> F["Thực thi trên TIAGo++"]
  F --> G["Quan sát và giám sát vết"]
  G --> E
```

## Chạy Lab 01 bằng Python {#lab-01}

Lab dùng thư viện chuẩn của **Python 3.10 trở lên**. Trên Ubuntu mới, cài hai công cụ sau nếu chưa có.

```bash
sudo apt-get update
sudo apt-get install -y git python3
```

Repo companion hiện yêu cầu quyền truy cập GitHub. Với tài khoản đã được cấp quyền, có thể clone bằng SSH hoặc HTTPS. Commit dưới đây là phiên bản dùng để kiểm bài lab.

```bash
git clone git@github.com:lacie-life/formal-logic-for-robotics.git
cd formal-logic-for-robotics
git checkout --detach d8bcf0b28417f019f97e21fe9c5a4dd452d8b4a8

python3 labs/01-task-model/kitchen_task.py
python3 -m unittest discover -s labs/01-task-model -v
```

Chương trình tìm được hai ID cùng khớp với “quả cam ở trạm nguyên liệu”. Nó cũng in lý do robot còn phải chờ, gồm người còn trong vùng, vùng chưa được quan sát, hoặc đế chưa dừng. Trạng thái cuối qua phép kiểm khi đế đã dừng đúng quầy, robot cầm đúng vật, tô ở đúng chỗ và không còn người trong vùng.

Có thể thử ngay phần logic chính bằng cách chép đoạn này vào `place_gate.py` rồi chạy `python3 place_gate.py`. Ba giá trị `True`, `False` và `None` lần lượt biểu thị có người, vùng trống và chưa có quan sát.

```python
def ready_to_place(*, parked_at_prep, holds_requested_item, bowl_at_prep, human_in_zone):
    return (
        parked_at_prep
        and holds_requested_item
        and bowl_at_prep
        and human_in_zone is False
    )


scene = dict(parked_at_prep=True, holds_requested_item=True, bowl_at_prep=True)
for human_in_zone in (True, None, False):
    allowed = ready_to_place(**scene, human_in_zone=human_in_zone)
    print(f"human_in_zone={human_in_zone!r} -> allowed={allowed}")
```

Bài tập đầu tiên là thêm biến `human_reported_ready=True` vào dữ liệu rồi giữ `human_in_zone=True`. Giải thích vì sao lời báo mới làm đổi trạng thái cuộc đối thoại trong khi quyết định đặt cam vẫn giữ nguyên.

## Cài Isaac Sim headless và WebRTC {#cai-dat}

Môi trường đã kiểm được dùng **Ubuntu 22.04, RTX 4090 và Docker với NVIDIA Container Toolkit**. Phiên bản simulator được ghim ở `nvcr.io/nvidia/isaac-sim:5.0.0`. Driver Linux đã chạy trên máy thí nghiệm là `550.144.03`. Mốc driver được ghi trong image là một điều kiện của bản phân phối. Kiểm tra khởi động trên GPU của mình vẫn là bước cần thiết. [Image Isaac Sim 5.0.0 trên NVIDIA NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/-/containers/isaac-sim/5.0.0/layers).

### 1. Kiểm tra driver trên máy Linux

```bash
nvidia-smi
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
```

Nếu `nvidia-smi` đã thấy GPU và máy có driver tương thích, tiếp tục dùng driver hiện tại. Với Ubuntu mới và chưa có driver, có thể dùng công cụ nhận diện phần cứng của Ubuntu. Chạy các lệnh cài driver và khởi động lại trong thời gian phù hợp nếu đó là máy dùng chung. [Ubuntu Server — cài driver NVIDIA](https://ubuntu.com/server/docs/how-to/graphics/install-nvidia-drivers/).

```bash
sudo apt-get update
sudo apt-get install -y ubuntu-drivers-common
ubuntu-drivers list
sudo ubuntu-drivers install
sudo reboot
```

Sau khi máy lên lại, chạy lại `nvidia-smi` trước khi chuyển sang Docker.

### 2. Cài Docker và NVIDIA Container Toolkit

Bỏ qua phần cài Docker nếu `docker version` đã thấy cả client và server. Đoạn dưới dùng nguồn package chính thức cho Ubuntu 22.04 `jammy`. [Docker Engine trên Ubuntu](https://docs.docker.com/engine/install/ubuntu/).

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl gnupg git python3
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
printf 'deb [arch=%s signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu jammy stable\n' \
  "$(dpkg --print-architecture)" | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null

sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io
sudo docker version
```

Thêm kho NVIDIA và cấu hình Docker runtime nếu máy chưa có runtime NVIDIA. Lệnh cuối khởi động lại Docker. Trên máy đã có runtime và workload, kiểm tra cấu hình hiện có trước khi áp dụng bước này. [NVIDIA Container Toolkit — cài đặt](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Kiểm tra GPU xuất hiện trong container. Dùng `sudo docker` nếu tài khoản của bạn chỉ được phép truy cập Docker qua `sudo`. Máy thí nghiệm có nhiều GPU nên chỉ định đúng một GPU cho mỗi lượt chạy.

```bash
docker pull nvcr.io/nvidia/isaac-sim:5.0.0
GPU_INDEX=0
docker run --rm --gpus "device=$GPU_INDEX" \
  --entrypoint nvidia-smi nvcr.io/nvidia/isaac-sim:5.0.0
```

### 3. Kết nối Tailscale và cài WebRTC client trên Windows

Cài Tailscale trên Linux bằng hai lệnh đầu nếu máy chưa có. Lệnh `tailscale up` có thể in link xác thực để mở trên trình duyệt máy cá nhân. Trên Windows, tải bộ cài, mở Tailscale và đăng nhập vào cùng tailnet. Sau đó lấy IPv4 của **máy Linux chạy Isaac Sim**. [Tailscale trên Linux](https://tailscale.com/docs/install/linux), [Tailscale trên Windows](https://tailscale.com/docs/install/windows).

```bash
curl -fsSL https://tailscale.com/install.sh | sh
sudo tailscale up
tailscale status
tailscale ip -4
```

Trên Windows, cài **Isaac Sim WebRTC Streaming Client** từ trang tải của NVIDIA. Tài liệu 5.1 đang cung cấp bộ cài Windows 1.1.5. Nếu cần đối chiếu với Isaac Sim 5.0.0, NVIDIA đã xác nhận client 1.0.6 tương thích với bản simulator này. Client nhận hình qua mạng. Container trên Linux chạy headless và giữ renderer cho stream. [Tải client Windows từ NVIDIA](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/download.html#latest-release), [NVIDIA — xác nhận client 1.0.6 cho Isaac Sim 5.0](https://forums.developer.nvidia.com/t/isaac-sim-headless-docker-streaming-to-webrtc-streaming-client/330619/7).

### 4. Chạy bếp và TIAGo++

Trong repo companion đã clone ở trên, chạy script tải asset và script mở stream. Script tải USD từ Lightwheel và AIS Bonn, rồi mount repo vào container. Image 5.0.0 phải có sẵn từ bước `docker pull`. Chỉ chạy sau khi đã đọc và chấp nhận điều khoản Isaac Sim mà script truyền vào container.

```bash
./scripts/fetch-assets.sh

TAILSCALE_IP=$(tailscale ip -4)
GPU_INDEX=0
./scripts/stream-kitchen.sh "$TAILSCALE_IP" "$GPU_INDEX"

docker logs -f formal-logic-kitchen
```

Mở client trên Windows và nhập địa chỉ `TAILSCALE_IP` của server. Script publish **TCP 49100** và **UDP 47998** trên IP Tailscale. Trong log, `KITCHEN_READY` cho biết scene và articulation đã tải. `KITCHEN_SMOKE_PASS` xuất hiện sau khi đế đi qua hai điểm dừng và cả hai tay đã qua phép kiểm chuyển động. Phiên đầu có thể mất thời gian để tải scene và khởi tạo bộ đệm render. Dùng `Ctrl+C` để thoát lệnh theo dõi log. [Script chạy bếp](https://github.com/lacie-life/formal-logic-for-robotics/blob/d8bcf0b28417f019f97e21fe9c5a4dd452d8b4a8/scripts/stream-kitchen.sh), [Cổng WebRTC của Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/manual_livestream_clients.html).

```bash
docker stop formal-logic-kitchen
docker start formal-logic-kitchen
```

Nếu chỉ muốn thử **image và WebRTC trước khi có quyền vào repo**, có thể chạy chính launcher NVIDIA với scene mặc định. Dừng container thử trước khi mở scene bếp vì cả hai dùng cùng cổng.

```bash
TAILSCALE_IP=$(tailscale ip -4)
GPU_INDEX=0
docker run --rm --name isaac-headless-smoke \
  --gpus "device=$GPU_INDEX" --shm-size=2g \
  --env ACCEPT_EULA=Y --env PRIVACY_CONSENT=N --env NVIDIA_DRIVER_CAPABILITIES=all \
  --publish "$TAILSCALE_IP:49100:49100/tcp" \
  --publish "$TAILSCALE_IP:47998:47998/udp" \
  --entrypoint /isaac-sim/runheadless.sh nvcr.io/nvidia/isaac-sim:5.0.0 \
  --no-ros-env --/app/window/hideUi=true \
  --/app/livestream/publicEndpointAddress="$TAILSCALE_IP" \
  --/app/livestream/port=49100
```

Nếu client chưa lên hình, xem `docker logs --tail 100 formal-logic-kitchen` và `docker port formal-logic-kitchen`. Trên Windows, `Test-NetConnection <IP-server> -Port 49100` kiểm tra TCP signaling. Nếu TCP thông mà video vẫn trống, kiểm tra tiếp đường UDP `47998` qua tailnet và chờ log báo streaming app đã tải. Nếu Python lab chạy được mà simulator chưa tải, vẫn có thể tiếp tục phần logic với các vết mẫu. [NVIDIA — livestream và các cổng mạng](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/manual_livestream_clients.html).

## Survey và lộ trình 16 bài {#lo-trinh}

Mình dùng **LTL trên vết hữu hạn (LTLf)** làm logic chính vì mỗi lượt gắp–đặt có điểm kết thúc. Ví dụ, nếu `h` là sự kiện quan sát thấy người đã lùi ra và `p` là sự kiện đặt vật, thì $\mathbf{F}(h \land \mathbf{X}\mathbf{F}p)$ yêu cầu có một lần đặt sau một lần người lùi ra. Điều kiện vùng chung tại **chính thời điểm đặt** vẫn cần kiểm riêng, vì người có thể quay lại sau khi đã lùi. [De Giacomo & Vardi — LTL trên vết hữu hạn](https://ijcai.org/proceedings/2013/132).

| Câu hỏi | Đọc và làm gì |
| --- | --- |
| **Sinh đặc tả thế nào?** | NASA FRET dùng ngôn ngữ có kiểm soát. NL2TL học dịch cấu trúc sau khi tách mệnh đề cụ thể. GraFT ràng buộc quá trình chọn token. Thử cùng một câu và đo riêng lỗi cấu trúc với lỗi đổi thứ tự. [FRET](https://ntrs.nasa.gov/citations/20220009659), [NL2TL](https://aclanthology.org/2023.emnlp-main.985/), [GraFT](https://proceedings.mlr.press/v267/english25a.html). |
| **Kiểm ý định thế nào?** | Sinh một vết mà hai công thức chấm khác nhau. Chuyển vết đó thành câu hỏi có thể trả lời, chẳng hạn “Nếu người đã lùi ra rồi quay lại, robot còn được đặt cam không?”. [ARTEMIS](https://cs.stanford.edu/~trippel/pubs/mendoza_ICSE26.pdf). |
| **Grounding và phối hợp ở đâu?** | Lang2LTL minh họa việc tách dịch cấu trúc thời gian khỏi gắn tham chiếu vào môi trường. Habitat 3.0 đưa người và robot vào các nhiệm vụ phối hợp trong nhà. Trong bếp này, ID của tô và phần việc của avatar cung cấp hai phép kiểm khác nhau. [Lang2LTL](https://proceedings.mlr.press/v229/liu23d.html), [Habitat 3.0](https://proceedings.iclr.cc/paper_files/paper/2024/file/430894999584d0bd358611e2ecf00b15-Paper-Conference.pdf). |

| Tuần | Hai bài | Đầu ra tự kiểm |
| --- | --- | --- |
| **1 — Logic và trạng thái** | **01.** Logic mệnh đề, vị từ, lượng từ. **02.** Hệ chuyển trạng thái và SAT/SMT. | Trạng thái bếp, ID đồ vật và lý do robot phải chờ. Dùng Python trước, rồi dùng Z3 kiểm có vết tới đích trong tối đa $H$ bước. [Lab 01](https://github.com/lacie-life/formal-logic-for-robotics/tree/d8bcf0b28417f019f97e21fe9c5a4dd452d8b4a8/labs/01-task-model), [Programming Z3](https://z3prover.github.io/papers/programmingz3.html). |
| **2 — LTLf** | **03.** Chấm vết với `F`, `G`, `X`, `U`. **04.** DFA và tích với mô hình. | Bộ vết lấy–chờ–đặt, trong đó có vết đổi thứ tự, vết chỉ là tiền tố và vết kết thúc thiếu bước. Đối chiếu evaluator với [FLLOAT](https://whitemech.github.io/flloat/). |
| **3 — Sinh cấu trúc** | **05.** DSL, AST có kiểu. **06.** So sánh mẫu câu, LLM sinh trực tiếp và sinh có ràng buộc. | Ba baseline dùng cùng một tập câu lệnh tiếng Việt. Viết grammar và schema với [Lark](https://lark-parser.readthedocs.io/en/stable/) và [Pydantic](https://docs.pydantic.dev/). |
| **4 — Kiểm chứng** | **07.** Parser, kiểu, số đối số và vị trí lỗi. **08.** Tính thỏa được, tương đương và phản ví dụ. | Một ví dụ sai cú pháp, một ví dụ mâu thuẫn và một công thức hợp lệ cho phép đặt quá sớm. Mỗi ví dụ có phép kiểm riêng. |
| **5 — Grounding và phân vai** | **09.** Đối tượng, đồng tham chiếu và câu hỏi làm rõ. **10.** Điều kiện phối hợp người–robot. | Hai quả cam cùng khớp, một chiếc tô bị dời và một người báo xong sớm. Log liên kết mỗi phán quyết với quan sát đã dùng. |
| **6 — Thực thi** | **11.** Ghép kế hoạch từ kỹ năng di chuyển, gắp, giữ, đặt. **12.** Behavior Trees và theo dõi tiền tố. | Kế hoạch có thể chạy lại. Khi quầy tạm bị chặn, robot cập nhật đường đi trong khi mục tiêu vẫn giữ nguyên. [py_trees](https://py-trees.readthedocs.io/en/devel/composites.html). |
| **7 — Sửa đặc tả** | **13.** Nhận diện thay đổi từ hội thoại. **14.** Kiểm và áp dụng phiên bản mới tại điểm chờ. | Lưu đề xuất thay đổi, dữ kiện đã hoàn tất và kết quả kiểm phần nhiệm vụ còn lại. Thử đổi tô trước khi đặt và sau khi đã đặt. |
| **8 — Capstone** | **15.** Tích hợp bếp, avatar, chat và monitor. **16.** Benchmark và ablation. | Bốn lượt chạy của hai demo. Đo parse rate, grounding, hoàn thành nhiệm vụ, số lượt hỏi lại và số lần vi phạm điều kiện vùng chung theo vết mô phỏng. |

Nên bắt đầu bằng ca **người báo xong khi vẫn còn ở quầy**. Khi có thể viết một vết chấp nhận và một vết bác bỏ cho ca đó, người đọc đã có một phép thử để dùng lại ở các bài sinh đặc tả, grounding và giám sát.
