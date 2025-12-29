import json
# from datetime import datetime
from pathlib import Path

class StepLogger:
    def __init__(self, log_dir: str, run_name: str):
        """
        log_dir: directory to save logs
        run_name: identifier like '1_batch', '200_sample', 'full_train'
        """
        Path(log_dir).mkdir(parents=True, exist_ok=True)

        # timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # self.log_path = Path(log_dir) / f"{run_name}_{timestamp}.jsonl"
        self.log_path = Path(log_dir) / f"{run_name}.jsonl"

        self.f = open(self.log_path, "w")

        print(f"[LOGGER] Writing logs to: {self.log_path}")

    def log(self, **kwargs):
        """
        kwargs: step-level metrics
        Example:
        logger.log(step=1, tokens_seen=1024, train_loss=3.1, lr=3e-4)
        """
        record = {
            # "datetime": datetime.now().isoformat(),
            **kwargs
        }
        self.f.write(json.dumps(record) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()