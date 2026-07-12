import json
import os
import argparse
import sys
import shutil # Import the shutil library for file operations

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

# Filename of your clean Jinja template
JINJA_TEMPLATE_FILE = "../prompts/qwen3_template.jinja"

# Target tokenizer configuration filename
TOKENIZER_CONFIG_FILE = "tokenizer_config.json"
# --- End of Configuration ---

def inject_chat_template(MODEL_DIR):
    """
    Injects the content of a Jinja file into tokenizer_config.json.
    """
    # Note: The original script had a potential bug here.
    # os.path.join will not work correctly if the second path is absolute.
    # Correctly building the paths:
    jinja_path = JINJA_TEMPLATE_FILE
    config_path = os.path.join(MODEL_DIR, TOKENIZER_CONFIG_FILE)
    dest_jinja_path = os.path.join(MODEL_DIR, "chat_template.jinja")

    try:
        # 1. Read the content of the clean Jinja template file
        print(f"🔄 Reading template file: {jinja_path}")
        with open(jinja_path, 'r', encoding='utf-8') as f:
            chat_template_content = f.read()

        shutil.copy2(jinja_path, dest_jinja_path)

        # 2. Load the existing tokenizer_config.json
        print(f"🔄 Loading configuration file: {config_path}")
        with open(config_path, 'r', encoding='utf-8') as f:
            tokenizer_config = json.load(f)

        # 3. Update or add the 'chat_template' field
        print("🔄 Updating the 'chat_template' field...")
        tokenizer_config['chat_template'] = chat_template_content

        # 4. Write the updated configuration back to the file
        print(f"🔄 Writing configuration back to: {config_path}")
        with open(config_path, 'w', encoding='utf-8') as f:
            # indent=2 makes the output JSON file readable
            # ensure_ascii=False ensures that special characters are written correctly
            json.dump(tokenizer_config, f, indent=2, ensure_ascii=False)
            
        print("\n✅ Success! The chat template has been successfully injected into tokenizer_config.json.")

    except FileNotFoundError as e:
        print(f"❌ Error: File not found. Please ensure the path is correct: {e.filename}")
    except json.JSONDecodeError:
        print(f"❌ Error: '{config_path}' is not a valid JSON file. Please fix it first.")
    except Exception as e:
        print(f"❌ An unknown error occurred: {e}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Output Rank Argparse')
    parser.add_argument('--model','-m', type=str, default = "checkpoints/Qwen/Qwen3-32B/SFT-pointwise-wa-relevance", help="the output dir of a finetuned model, such as './checkpoints/Qwen/Qwen3-32B/SFT-pointwise-woevidence/'")
    args = parser.parse_args()

    inject_chat_template(args.model)