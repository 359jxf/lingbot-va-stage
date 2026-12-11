import pickle
import pprint
from pathlib import Path

def dump_pkl_to_txt(pkl_path, txt_path=None, limit=None):
    pkl_path = Path(pkl_path)
    if txt_path is None:
        txt_path = pkl_path.with_suffix(".txt")

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    if limit is not None and isinstance(data, (list, tuple)):
        data = data[:limit]

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(pprint.pformat(data, width=120))
    print(f"导出完成：{txt_path}")


if __name__ == "__main__":
    dump_pkl_to_txt("/home/jiaxin/src/RoboTwin/results/eval_policy_rollout/stseed-10000/online_buffers/idm_buffer_update_000000.pkl", limit=200)  # 只导出前200条