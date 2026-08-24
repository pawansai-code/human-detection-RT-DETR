import time
import subprocess
from datetime import datetime

def main():
    print("==================================================")
    print("   AUTOMATED DISK CLEANUP WATCHDOG STARTED")
    print("==================================================")
    print("This script will run in the background and clean up")
    print("useless models every 60 seconds while you train.")
    print("Press Ctrl+C to stop it when your training finishes!")
    print("==================================================\\n")

    cleanup_script = "/home/mahi/Documents/human_detection/scripts/cleanup_checkpoints.py"

    try:
        while True:
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{current_time}] Running cleanup scan...")
            
            # Execute the cleanup script we already perfected
            result = subprocess.run(["python3", cleanup_script], capture_output=True, text=True)
            
            # Print the output of the cleanup script
            output = result.stdout.strip()
            if output:
                # We only want to print if it actually found or deleted something interesting, 
                # but since it always prints "Scanning...", we can just print it all 
                # or filter it to keep the terminal clean.
                if "Cleaned up" in output or "Freed" in output:
                    print("\\n--- Cleanup Action Taken! ---")
                    print(output)
                    print("-----------------------------\\n")
                else:
                    # Print a smaller status to know it's alive
                    print(f"[{current_time}] Scan complete. No new files to delete.")
            
            if result.stderr:
                print(f"Error during scan: {result.stderr}")

            # Sleep for 60 seconds before checking again
            time.sleep(60)

    except KeyboardInterrupt:
        print("\\n==================================================")
        print("   WATCHDOG STOPPED SAFELY BY USER")
        print("==================================================")

if __name__ == "__main__":
    main()
