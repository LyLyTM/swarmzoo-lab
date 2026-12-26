# swarmzoo-lab

Mô hình hữu hạn **chính xác** (số hữu tỉ `Fraction`, thư viện chuẩn thuần)
của điều phối job HPC đa tác tử — tự hình thức hoá từ abstract của bài
[SwarmZoo: A Diagnostic Benchmark for Multi-Agent HPC Job Scheduling](https://arxiv.org/abs/2612.36191)
(Hongwei Jin, Krishnan Raghavan, arXiv:2612.36191, nộp 22/12/2026).

> Chỉ đọc abstract. Chín môi trường PettingZoo, trace Parallel Workloads
> Archive, hai biến thể PPO và mọi số liệu của bài báo (turnaround trong
> khoảng 0,6 tick so với ngẫu nhiên, arbitration chiếm phần lớn lợi ích
> giao thức…) **không** được tái lập ở đây. Mọi con số dưới đây là của
> mô hình nhỏ tự định nghĩa trong repo.

## Mô hình

- **Va chạm đồng thời**: `m` dispatcher cùng claim job mỗi tick; conflict
  resolver cấp mỗi job cho một người claim, người thua idle. Job đơn vị:
  tick có `d` job phân biệt được claim thì xong `d` job. Makespan kỳ vọng
  là DP exact theo phân phối của `d`.
- **Chính sách**: xác định giống hệt nhau (cùng claim job đầu bảng), ngẫu
  nhiên đều độc lập, arbitration hoàn hảo, tương quan lựa chọn `rho`,
  exploration `eps` độc lập/dùng chung seed, visibility một phần (mask
  độc lập/dùng chung), arbitration một phần, fallback re-pick.
- **Cơ chế bật từng cái một** như tinh thần SwarmZoo: thứ tự job (census
  kích thước), định tuyến dị thể (census ma trận thời lượng 3×3, luật xếp
  hạng cặp job–cluster), cluster riêng/chung (census tải), lỗi (claim
  phân biệt/trùng lặp/hybrid), quyền sở hữu ích kỷ (game credit 2×2),
  tải hàng đợi (birth–death buffer hữu hạn exact), luật resolver theo
  tốc độ/công bằng.

## Phát hiện chính (exact)

- **Dispatcher xác định giống hệt nhau tự triệt tiêu**: makespan đúng `n`
  bất kể `m` — thêm dispatcher lãi đúng 0. Ngẫu nhiên đều `m=4, n=12`:
  4,2586; arbitration: 3. Kỳ vọng job phân biệt `m=4`: `k=4` chỉ 175/64
  = 2,7344, `k=12` là 3,5272 — va chạm ăn mòn nhất khi hàng đợi ngắn.
- **Tương quan là kẻ thù, exploration chỉ cứu khi độc lập**: makespan
  theo `rho` lồi và bùng nổ (0 → 4,2586; 1/2 → 6,2428; 3/4 → 8,1915;
  1 → 12). Exploration `eps` độc lập giảm đơn điệu về ngẫu nhiên, nhưng
  **exploration dùng chung seed vô giá trị exact**: makespan 12 với mọi
  `eps`, kể cả `eps=1` — cùng tham số/cùng seed thì "khám phá" vẫn va chạm.
- **Giấu bớt hàng đợi giúp — nếu mask độc lập**: quy tắc xác định
  "job tốt nhất nhìn thấy", `m=3, n=6`: nhìn toàn bộ (`v=1`) makespan 6
  (va chạm toàn phần), `v=1/2` chỉ 3,6108, `v=1/4` 4,6169 — tối ưu trong
  khoảng trong. Nhưng mask **dùng chung** luôn tệ hơn nhìn toàn bộ
  (`v=1/2`: 7,5910; `v=1/8`: 21,5800 vì idle hàng loạt). Đúng như abstract
  gợi ý: giấu hàng đợi tốt hay xấu tuỳ tương quan lựa chọn.
- **Va chạm phá huỷ hoàn toàn lợi ích thứ tự job**: census 243 bộ kích
  thước `{1,2,3}^5`, `m=2` (tổng thời gian hoàn thành): arbitration-SJF
  tối ưu 243/243 (trung bình 15,7778), arbitration-FIFO 17,3580, còn
  identical-SJF 25,5556 — tệ hơn arbitration-FIFO ở **243/243** trường
  hợp, thậm chí tệ hơn arbitration-LJF (19,4815). Biết thứ tự đúng mà
  không phân xử va chạm thì thua không biết gì nhưng có phân xử.
- **Xếp hạng cặp job–cluster theo regret thắng xếp theo thời lượng**:
  census 19.683 ma trận 3×3 giá trị `{1,2,4}`: greedy theo regret
  (mất mát nếu mất cluster này) đạt tối ưu 16.248/19.683, makespan trung
  bình 2,4945; theo speedup 15.483 / 2,5667; theo thời lượng tuyệt đối
  chỉ 13.223 / 2,8217; tối ưu 2,2278. Dưới tắc nghẽn, "cặp nhanh nhất"
  là tiêu chí greedy tệ nhất trong ba tiêu chí.
- **Chia sẻ cluster không bao giờ thua, chia sẻ + va chạm thì thua**:
  census tải `(a,b) ∈ 0..8²`: shared+arbitration thắng private 56/80,
  hoà 24, thua 0, lãi trung bình 5/4 tick. Nhưng shared+identical-greedy
  (1 job/tick) tệ hơn private ở 64/80 — gộp pool mà không phân xử thì
  tệ hơn giữ riêng.
- **Claim trùng lặp chỉ là bảo hiểm cuối trận**: 2 dispatcher, lỗi `f`
  mỗi lần thử. Throughput distinct `2(1−f)` luôn thắng duplicate
  `1−f²` (tỉ lệ `(1+f)/2 < 1`), nên duplicate chỉ thắng khi `n` nhỏ,
  `f` lớn (`n=6, f=9/10`: 31,5789 so 34,7500) và thua khi `n` lớn
  (`n=24, f=9/10`: 126,3158 so 124,7500). **Hybrid** (distinct khi còn
  ≥2 job, duplicate job cuối) trội cả hai trên toàn lưới kiểm chứng.
- **Ích kỷ: mọi chênh lệch giá trị đều gây va chạm Nash duy nhất**:
  game credit 2 dispatcher/2 job, `v_high > v_low` bất kỳ (kể cả 3/2 so
  1) thì Nash thuần duy nhất là cả hai cùng claim job giá trị cao, chi
  phí xã hội 3 so 2 khi chia nhau (+50%). Giá trị bằng nhau thì Nash xấu
  vẫn tồn tại song song Nash tốt. Phí va chạm `> (v_high − v_low)/2`
  mỗi người là đủ để Nash chia nhau thắng.
- **Hàng đợi: ngẫu nhiên ổn định cùng ngưỡng với arbitration, identical
  thì bão hoà sớm**: tốc độ phục vụ ngẫu nhiên `k(1−(1−1/k)^m)` tiến tới
  `m` khi `k` lớn (m=4: k=16 là 3,6404, k=64 là 3,9072) nên va chạm chỉ
  cắn ở hàng đợi ngắn. Buffer 16, `m=4, lambda=1,5`: identical turnaround
  14,0244 và mất 33,37% job; random 1,2808 mất ~0; arbitration 1,0298.
  Khoảng cách random–arbitration lớn nhất ở tải vừa-cao
  (`lambda=3,5`: 2,9566 so 1,8605).
- **Arbitration một phần: một kẻ ngoài cuộc là miễn phí**: `m=4, n=12`,
  3/4 dispatcher vào giao thức đã đạt makespan tối ưu 3 (job của kẻ
  ngoài + 3 job phân biệt); 1/4 đã giảm một nửa (6). Fallback re-pick
  `m−1` vòng trong tick tương đương arbitration. Resolver: tốc độ
  (1,2,4) cùng claim một job, ưu tiên cố định vào dispatcher chậm nhất
  tốn 1, chọn nhanh nhất 1/4, ngẫu nhiên/luân phiên cùng trung bình
  7/12 nhưng khác công bằng.

## Chạy

```bash
python3 -m unittest discover -s tests -v
python3 benchmarks/run_benchmarks.py
```

Benchmark in 10 bảng, khoảng 17 giây, thư viện chuẩn thuần.

## English summary

Exact finite models (rational arithmetic, standard library only) of
multi-agent HPC job dispatch, self-formalised from the SwarmZoo abstract
(arXiv:2612.36191; the paper's environments, traces and numbers are not
reproduced). Identical deterministic dispatchers gain exactly nothing
from extra agents (makespan `n` for any `m`); random choice beats them
(4.2586 vs 12 at `m=4, n=12`) and arbitration reaches 3. Exploration
with a shared seed is exactly worthless at every rate, while independent
exploration interpolates to random. Hiding part of the queue helps a
deterministic rule only with independent visibility masks (`v=1/2`:
3.6108 vs 6 full visibility; shared masks are always worse). Collision
completely destroys job-ordering value: identical-SJF loses to
arbitrated FIFO in 243/243 census cases. Greedy pair ranking by regret
beats ranking by duration (optimal in 16,248 vs 13,223 of 19,683
matrices). Sharing clusters never loses with arbitration (56 wins, 24
ties, 0 losses) but loses to private clusters in 64/80 cases under
collision. Duplicate claims are only endgame insurance; a hybrid
dominates. Any credit gap makes collision the unique Nash equilibrium
(social cost 3 vs 2), deterred by a fee above half the gap. Random
dispatch is queue-stable at the same threshold as arbitration; identical
dispatch saturates at arrival rate 1. One arbitration outsider out of
four is free.

## Giấy phép

MIT.
