import os

def export_codebase():
    output_file = 'gaze_detection_codebase.txt'
    exclude_dirs = {'.git', '.venv', 'node_modules', '__pycache__', 'build'}
    exclude_exts = {'.pkl', '.pt', '.task', '.mp4', '.png', '.jpg', '.jpeg', '.csv', '.DS_Store'}
    
    with open(output_file, 'w', encoding='utf-8') as outfile:
        for root, dirs, files in os.walk('.'):
            # Modify dirs in-place to skip excluded directories
            dirs[:] = [d for d in dirs if d not in exclude_dirs]
            
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in exclude_exts or file == output_file or file == 'export_code.py':
                    continue
                
                filepath = os.path.join(root, file)
                
                try:
                    with open(filepath, 'r', encoding='utf-8') as infile:
                        content = infile.read()
                        
                    outfile.write(f"\n\n{'='*80}\n")
                    outfile.write(f"FILE: {filepath}\n")
                    outfile.write(f"{'='*80}\n\n")
                    outfile.write(content)
                except Exception as e:
                    outfile.write(f"\n\n[Error reading file {filepath}: {e}]\n")

if __name__ == '__main__':
    export_codebase()
