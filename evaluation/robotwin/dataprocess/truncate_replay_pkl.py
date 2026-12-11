import pickle
import argparse


def modify_active_sample_ids_range(pkl_path, output_path, start_idx: int, end_idx: int):
    """
    生成 idm_000000000xxx 格式，闭区间 [start_idx, end_idx]
    :param pkl_path: 原始pkl路径
    :param output_path: 输出pkl路径
    :param start_idx: 起始数字（闭区间）
    :param end_idx: 结束数字（闭区间）
    """
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    new_ids = [f"idm_{i:012d}" for i in range(start_idx, end_idx + 1)]
    data["active_sample_ids"] = new_ids
    print(f"Set active_sample_ids count={len(new_ids)}")
    print(f"first: {new_ids[0]}, last: {new_ids[-1]}")

    with open(output_path, "wb") as f:
        pickle.dump(data, f)
    print(f"saved modified pkl -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Modify active_sample_ids to idm_000000000xxx range(closed interval)"
    )
    parser.add_argument("--pkl", type=str, required=True, help="original pkl file path")
    parser.add_argument("--out", type=str, required=True, help="output modified pkl path")
    parser.add_argument("--start_idx", type=int, required=True, help="start number, closed")
    parser.add_argument("--end_idx", type=int, required=True, help="end number, closed")
    args = parser.parse_args()

    modify_active_sample_ids_range(args.pkl, args.out, args.start_idx, args.end_idx)