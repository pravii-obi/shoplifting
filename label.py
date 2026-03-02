import os

# Define old-to-new class mapping
class_mapping = {
    0: 0,  # Customer-Bagpack → Normal (0)
    1: 1,  # Product-Picked → Shoplifting (1)
    2: 0,  # Regular → Normal (0)
    3: 1,  # Shoplifting → Shoplifting (1)
    4: 1   # Suspect → Shoplifting (1)
}

# Paths to train, val, and test label folders
base_dir = "D:/project/shoplifting_dataset1"  # Change this to your dataset's root directory
label_folders = ["train/labels", "valid/labels", "test/labels"]

for folder in label_folders:
    folder_path = os.path.join(base_dir, folder)
    
    if not os.path.exists(folder_path):
        print(f"Skipping missing folder: {folder_path}")
        continue

    for filename in os.listdir(folder_path):
        if filename.endswith(".txt"):
            file_path = os.path.join(folder_path, filename)
            with open(file_path, "r") as f:
                lines = f.readlines()

            new_lines = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) > 0:
                    old_class = int(parts[0])
                    new_class = class_mapping.get(old_class, old_class)  # Get new class index
                    parts[0] = str(new_class)
                    new_lines.append(" ".join(parts))

            # Write updated labels back to the file
            with open(file_path, "w") as f:
                f.write("\n".join(new_lines))

    print(f"Updated labels in: {folder_path}")

print("Label update complete for all datasets!")