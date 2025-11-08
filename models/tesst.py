import h5py

filename = "./models/wpod-net.h5"

with h5py.File(filename, "r") as f:
    print("Cấu trúc file:")
    def print_structure(name):
        print(name)
    f.visit(print_structure)
