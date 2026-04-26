from jtop import jtop
import time
import csv
from datetime import datetime

CSV_FILE = "jtop_metrics.csv"
TEXT_FILE = "jtop_metrics_pretty.txt"
SAMPLE_INTERVAL = 1 #seconds
CPU_CORES = 4

def get_metrics(stats):
    cpu_values = [stats.get(f"CPU{i}", 0) for i in range(1, CPU_CORES + 1)]
    cpu_average = sum(cpu_values) / CPU_CORES

    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "cpu": round(cpu_average, 1),
        "gpu": round(stats.get("GPU", 0), 1),
        "ram": round(stats.get("RAM", 0), 2),
        "temp_cpu": round(stats.get("Temp CPU", 0), 1),
        "temp_gpu": round(stats.get("Temp GPU", 0), 1),
    }

def main():
    print("Starting Jetson logger...")
    print(f"CSV output:  {CSV_FILE}")
    print(f"Text output: {TEXT_FILE}")
    print("Press CTRL + C to stop.\n")

    with jtop() as jetson:
        with open(CSV_FILE, "w", newline="") as csv_file, open(TEXT_FILE, "w") as text_file:
            writer = csv.writer(csv_file)

            writer.writerow([
                "Timestamp",
                "CPU Usage (%)",
                "GPU Usage (%)",
                "RAM Used (GB)",
                "CPU Temperature (°C)",
                "GPU Temperature (°C)"
            ])

            try:
                while jetson.ok():
                    m = get_metrics(jetson.stats)

                    writer.writerow([
                        m["timestamp"],
                        m["cpu"],
                        m["gpu"],
                        m["ram"],
                        m["temp_cpu"],
                        m["temp_gpu"]
                    ])

                    text_file.write(
                        f"{m['timestamp']}\n"
                        f"  System Usage:\n"
                        f"    CPU Usage: {m['cpu']}%\n"
                        f"    GPU Usage: {m['gpu']}%\n"
                        f"\n"
                        f"  Memory:\n"
                        f"    RAM Used: {m['ram']} GB\n"
                        f"\n"
                        f"  Temperature:\n"
                        f"    CPU Temperature: {m['temp_cpu']} °C\n"
                        f"    GPU Temperature: {m['temp_gpu']} °C\n"
                        f"\n"
                        f"----------------------------------------\n\n"
                    )

                    csv_file.flush()
                    text_file.flush()

                    print(
                        f"{m['timestamp']} | "
                        f"CPU {m['cpu']}% | "
                        f"GPU {m['gpu']}% | "
                        f"RAM {m['ram']}GB | "
                        f"CPU Temp {m['temp_cpu']}°C | "
                        f"GPU Temp {m['temp_gpu']}°C"
                    )

                    time.sleep(SAMPLE_INTERVAL)

            except KeyboardInterrupt:
                print("\nLogging stopped by user")
                print(f"Saved CSV file:  {CSV_FILE}")
                print(f"Saved text file: {TEXT_FILE}")

if __name__ == "__main__":
    main()
