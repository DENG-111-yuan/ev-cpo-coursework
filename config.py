##模型参数定义
from dataclasses import dataclass, asdict
from pathlib import Path
import json


@dataclass(frozen=True)
class EVConfig:
    # 时间步长，单位：小时
    time_step_hours: float = 1.0

    # 电池能量参数，单位：kWh
    capacity: float = 24.0
    energy_min: float = 2.4
    energy_target: float = 24.0

    # 充放电功率限制，单位：kWh
    max_charge_energy: float = 6.0
    max_discharge_energy: float = 6.0

    # 折扣因子和约束阈值
    gamma: float = 0.995
    cost_limit: float = 0.1


if __name__ == "__main__":
    config = EVConfig()
    config_dict = asdict(config)

    project_root = Path(__file__).resolve().parents[1]
    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    output_file = reports_dir / "model_config.json"
    output_file.write_text(
        json.dumps(config_dict, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(config_dict, indent=2))
    print("\n模型参数已保存：", output_file)