# EKF-SLAM
### Solving the Simultaneous Localization and Mapping (SLAM) problem using an Extended Kalman Filter

Данные для тестирования Ford: https://avdata.ford.com/downloads/default.aspx

## CitrusFarm

Собрать трёхтопиковый `citrus_farm_7_14.bag` из официальных шардов 07_14B (`odom`, IMU, RTK):

```bash
python3 data/make_citrus_farm_bag.py
```

Прогон EKF и интерактивный HTML (каждый N-й RTK, по умолчанию N=10):

```bash
python3 tests/EKF_citrus_farm_test.py
python3 data/export_citrus_ekf_viz.py -n 10
```

Отчёт: `results/citrus_ekf_viz.html`.
