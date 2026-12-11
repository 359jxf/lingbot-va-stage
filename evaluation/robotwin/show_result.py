import os
import json
import matplotlib.pyplot as plt
import glob
import re

# 目标指标文件夹
metric_dir = "/home/jiaxin/src/RoboTwin/results/eval_policy_rollout/stseed-10000/metrics"
# 匹配所有online_update_*.json
json_paths = glob.glob(os.path.join(metric_dir, "online_update_*.json"))

if not json_paths:
    print("错误：路径下未找到任何 online_update_*.json 文件，请检查路径！")
    exit()

# ===== 修复后的提取函数：正则提取数字 =====
def get_step_num(file_path):
    fname = os.path.basename(file_path)
    # 正则：严格匹配 online_update_数字.json，后面不能带任何字符
    pattern = r"^online_update_(\d+)\.json$"
    match = re.fullmatch(pattern, fname)
    if not match:
        return None
    return int(match.group(1))

# -------- 修复重点：先过滤，再排序 --------
valid_list = []
for p in json_paths:
    s = get_step_num(p)
    if s is not None:
        valid_list.append((s, p))

if not valid_list:
    print("错误：没有符合格式的 online_update_xxx.json 文件，跳过idm_complete这类后缀文件")
    exit()

# 按step升序
valid_list.sort(key=lambda x: x[0])
steps_all = [item[0] for item in valid_list]
filepaths_all = [item[1] for item in valid_list]

# 存储曲线数据
update_steps = []
task_succ = []
policy_succ = []
idm_succ = []

# 循环读取每个json
for step, file in zip(steps_all, filepaths_all):
    update_steps.append(step)
    with open(file, "r", encoding="utf-8") as f:
        data = json.load(f)
        task_succ.append(data["task_success_rate"])
        policy_succ.append(data["policy_rollout_success_rate"])
        idm_succ.append(data["idm_rollout_success_rate"])

# 绘图
plt.figure(figsize=(11,6))
plt.plot(update_steps, task_succ, marker="s", label="task_success_rate", linewidth=2)
plt.plot(update_steps, policy_succ, marker="o", label="policy_rollout_success_rate", linewidth=2)
plt.plot(update_steps, idm_succ, marker="^", label="idm_rollout_success_rate", linewidth=2)
plt.xlabel("Online Update Step")
plt.ylabel("Success Rate")
plt.title("Task & Policy & IDM Rollout Success Rate Trend")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

# 若报权限错误，把下面路径改成当前工作目录：output_img = "success_rate_trend.png"
output_img = os.path.join(metric_dir, "success_rate_trend.png")
try:
    plt.savefig(output_img, dpi=300)
except PermissionError:
    print(f"警告：无目录写入权限，保存到当前目录！")
    output_img = "success_rate_trend.png"
    plt.savefig(output_img, dpi=300)
plt.close()

# 输出统计信息
print(f"共读取 {len(update_steps)} 个有效指标文件（已过滤带额外后缀的json）")
print(f"更新步长范围：min={update_steps[0]}, max={update_steps[-1]}")
print(f"折线图已保存至：{os.path.abspath(output_img)}")
print("\n前5组数据预览：")
for i in range(min(5, len(update_steps))):
    print(f"step={update_steps[i]:<6} task={task_succ[i]:.4f} | policy={policy_succ[i]:.4f} | idm={idm_succ[i]:.4f}")