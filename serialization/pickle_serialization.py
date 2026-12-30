import pickle
import pprint

# Path to your pickle file
file_path = r"C:\GitHub\Transformer-Hawkes-Process\data_hawkes\dev.pkl"

# Path for the readable output file
output_path = r"C:\GitHub\Transformer-Hawkes-Process\data_hawkes\dev_readable.txt"

# Load the pickle file
with open(file_path, "rb") as f:
    data = pickle.load(f, encoding="latin1")

# Check the structure in the terminal
print("Data type:", type(data))

if isinstance(data, dict):
    print("Keys:", data.keys())

print("\nFirst event:")
print(data["dev"][0][0])

print("\nEvent fields:")
print(data["dev"][0][0].keys())

# Convert the entire Python object into readable text
readable_data = pprint.pformat(
    data,
    indent=4,
    width=120,
    sort_dicts=False
)

# Write it to a text file
with open(output_path, "w", encoding="utf-8") as f:
    f.write(readable_data)

print(f"\nReadable data saved to:\n{output_path}")