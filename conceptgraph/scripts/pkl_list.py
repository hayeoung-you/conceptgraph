import gzip
import pickle

with gzip.open("/media/hayeoung/B0880E72880E36FE/cg_data/Replica/room0/exps/r_mapping_stride20/pcd_r_mapping_stride20.pkl.gz", "rb") as f:
    data = pickle.load(f)

objects = data["objects"]         # 객체 정보 (MapObjectList)
class_names = data["class_names"]
class_colors = data["class_colors"]