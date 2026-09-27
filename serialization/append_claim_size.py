import pickle
import pprint
import numpy as np

# IMPORTANT: Load the original pickle, NOT test_readable.txt
input_path = (
    r"C:\GitHub\Transformer-Hawkes-Process\data_hawkes"
    r"\dev.pkl"
)

output_pickle_path = (
    r"C:\GitHub\Transformer-Hawkes-Process\data_hawkes"
    r"\dev_with_claim_size.pkl"
)

output_text_path = (
    r"C:\GitHub\Transformer-Hawkes-Process\data_hawkes"
    r"\dev_with_claim_size_readable.txt"
)

# Load original pickle
with open(input_path, "rb") as f:
    data = pickle.load(f, encoding="latin1")

# Mapping:
# type 0 -> claim size 3
# type 1 -> claim size 5
# type 2 -> claim size 2
# type 3 -> claim size 4
# type 4 -> claim size 1
claim_size_mapping = {
    0: 3,
    1: 5,
    2: 2,
    3: 4,
    4: 1
}

# Add claim_size to every event
for sequence in data["dev"]:
    for event in sequence:

        event_type = int(event["type_event"])

        event["claim_size"] = np.float32(
            claim_size_mapping[event_type]
        )

# Check first five modified events
print("First five modified events:")

for event in data["dev"][0][:5]:
    print(event)

# Save modified data as pickle
with open(output_pickle_path, "wb") as f:
    pickle.dump(data, f, protocol=0)

# Also create a human-readable version
readable_data = pprint.pformat(
    data,
    indent=4,
    width=120,
    sort_dicts=False
)

with open(output_text_path, "w", encoding="utf-8") as f:
    f.write(readable_data)

print("\nModified pickle saved to:")
print(output_pickle_path)

print("\nReadable version saved to:")
print(output_text_path)