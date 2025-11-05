
import argparse
import os
from huggingface_hub import HfApi, create_repo

def upload_to_hf(repo_name, checkpoint_path, organization):
    """
    Uploads a checkpoint to the Hugging Face Hub.
    """
    try:
        # Create the repository
        repo_url = create_repo(repo_id=f"{organization}/{repo_name}", exist_ok=True)
        print(f"Repository created or already exists: {repo_url}")

        api = HfApi()
        api.upload_folder(
            folder_path=checkpoint_path,
            repo_id=f"{organization}/{repo_name}",
            repo_type="model",
        )
        print("Upload complete.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Upload a checkpoint to the Hugging Face Hub.")
    parser.add_argument("--repo_name", type=str, required=True, help="The name of the repository on Hugging Face.")
    parser.add_argument("--checkpoint_path", type=str, required=True, help="The local path to the checkpoint directory.")
    parser.add_argument("--organization", type=str, required=True, help="The Hugging Face username or organization.")
    args = parser.parse_args()

    upload_to_hf(args.repo_name, args.checkpoint_path, args.organization)
