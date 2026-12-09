import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import importlib
from scipy.interpolate import interp1d
from scipy.stats import chi2

import sys
root_path = Path(__file__).parent.parent
sys.path.insert(0, str(root_path))

import ekf.class_ekf
importlib.reload(ekf.class_ekf)
from ekf.class_ekf import EKF

import data.citrus_farm_data_adapter
importlib.reload(data.citrus_farm_data_adapter)
from data.citrus_farm_data_adapter import CitrusFarmDataAdapter

USE_EVERY_N = 40
N_LIST = [1, 5, 10, 40]

Q_DENSITY = [0.02, 0.002, 1e-4]
R_XY_STD = 0.03
P0 = [0.05**2, 0.05**2, 0.03**2]

GATE_PROB = 0.99
GATE = chi2.ppf(GATE_PROB, 2)
MAX_REJECTS = 5

Q_SCALE_LIST = [0.25, 1, 4, 16]
R_STD_LIST = [0.02, 0.05, 0.1]

bag_path = root_path / "citrus_farm_7_14.bag"
adapter = CitrusFarmDataAdapter(bag_path)

counts = {'init': 0, 'predict': 0, 'rtk': 0}

# for action, value, timestamp in adapter:
#     counts[action] = counts.get(action, 0) + 1
    
#     # if action == 'predict':
#     #     if initial_pose_set:
#     #         ekf.predict(value)
#     if action == 'predict':
#         if initial_pose_set:
#             ekf.predict(value)
#             est_times.append(timestamp)
#             est_x.append(ekf.x[0]); est_y.append(ekf.x[1])

#     elif action == 'update':
#         if not initial_pose_set:
#             ekf.set_pose(value)
#             initial_pose_set = True
#         else:
#             ekf.update(value)

#         est_times.append(timestamp)
#         est_x.append(ekf.x[0])
#         est_y.append(ekf.x[1])

#     elif action == 'ground_truth':
#         gt_times.append(timestamp)
#         gt_x.append(value[0])
#         gt_y.append(value[1])

events = []
for action, value, timestamp in adapter:
    counts[action] = counts.get(action, 0) + 1
    events.append((action, value, timestamp))

print(f"Обработано: Predict={counts['predict']}, RTK={counts['rtk']}")
print(f"Начальная поза из RTK: x={adapter.init_pose[0]:.2f}, y={adapter.init_pose[1]:.2f}, "
      f"yaw={adapter.init_pose[2]:.3f} рад ({np.degrees(adapter.init_pose[2]):.1f}°)")
print(f"Интервалы одометрии > 0.1 с: {adapter.n_gaps} (суммарно {adapter.gap_time:.2f} с), "
      f"пропущено с dt <= 0: {adapter.n_skipped}")

gt_raw = np.array([(ts, v[0], v[1]) for a, v, ts in events if a == 'rtk'], dtype=float)
gt_times = gt_raw[:, 0]
gt_x = gt_raw[:, 1]
gt_y = gt_raw[:, 2]

t0 = gt_times[0]
duration = (gt_times[-1] - gt_times[0]) / 1e9
rtk_rate = len(gt_times) / duration
path_len = sum(np.hypot(v[0], v[1]) for a, v, ts in events if a == 'predict')
rtk_path = np.sum(np.hypot(np.diff(gt_x), np.diff(gt_y)))
v_mean = rtk_path / duration

print(f"Длительность: {duration:.0f} с, RTK: {rtk_rate:.2f} Гц")
print(f"Путь по одометрии: {path_len:.0f} м, по RTK: {rtk_path:.0f} м (отношение {path_len / rtk_path:.3f})")
print(f"N={USE_EVERY_N}: update раз в {USE_EVERY_N / rtk_rate:.1f} с (~{USE_EVERY_N / rtk_rate * v_mean:.1f} м пути)")
print(f"Параметры: q_density={Q_DENSITY}, σ_RTK={R_XY_STD} м, порог NIS={GATE:.2f} (p={GATE_PROB})")


def run_ekf(events, n, q_scale=1.0, r_std=R_XY_STD, gate=GATE):
    ekf = EKF(q_density=np.asarray(Q_DENSITY) * q_scale, r_xy=r_std)

    est_times = []
    est_x = []
    est_y = []
    upd_xy = []
    upd_log = []

    rtk_counter = 0
    reject_streak = 0

    for action, value, timestamp in events:
        if action == 'init':
            ekf.set_pose(value, P0)
            est_times.append(timestamp); est_x.append(ekf.x[0]); est_y.append(ekf.x[1])

        elif action == 'predict':
            ekf.predict(value)
            est_times.append(timestamp); est_x.append(ekf.x[0]); est_y.append(ekf.x[1])

        elif action == 'rtk':
            rtk_counter += 1
            if n is not None and rtk_counter % n == 0:
                info = ekf.update_pos(value[:2], gate=gate, force=reject_streak >= MAX_REJECTS)
                innov_norm = np.linalg.norm(info['innov'])

                if info['accepted']:
                    reject_streak = 0
                    K = info['K']
                    upd_xy.append(value[:2])
                    est_times.append(timestamp); est_x.append(ekf.x[0]); est_y.append(ekf.x[1])
                    upd_log.append((timestamp, innov_norm, info['nis'], 1.0, K[0, 0], K[1, 1], K[2, 0], K[2, 1]))
                else:
                    reject_streak += 1
                    upd_log.append((timestamp, innov_norm, info['nis'], 0.0, np.nan, np.nan, np.nan, np.nan))

    return (np.array(est_times), np.array(est_x), np.array(est_y),
            np.array(upd_xy).reshape(-1, 2), np.array(upd_log).reshape(-1, 8))


def evaluate(est_times, est_x, est_y, exclude_t=None):
    t, idx = np.unique(est_times, return_index=True)
    ex = est_x[idx]
    ey = est_y[idx]

    mask = (gt_times >= t[0]) & (gt_times <= t[-1])
    if exclude_t is not None:
        mask &= ~np.isin(gt_times, exclude_t)

    interp_x = interp1d(t, ex, kind='linear', fill_value="extrapolate")
    interp_y = interp1d(t, ey, kind='linear', fill_value="extrapolate")

    ekf_at_gt_x = interp_x(gt_times[mask])
    ekf_at_gt_y = interp_y(gt_times[mask])

    # 3. Расчет ошибки
    error = np.sqrt((ekf_at_gt_x - gt_x[mask])**2 + (ekf_at_gt_y - gt_y[mask])**2)
    return gt_times[mask], error


def stats(error):
    if len(error) < 30:
        return {k: np.nan for k in ('mean', 'median', 'p95', 'max', 'std', 'rmse')}
    return {
        'mean': np.mean(error),
        'median': np.median(error),
        'p95': np.percentile(error, 95),
        'max': np.max(error),
        'std': np.std(error),
        'rmse': np.sqrt(np.mean(error**2)),
    }


def fmt(v, w, p=3):
    return f"{'-':>{w}}" if not np.isfinite(v) else f"{v:>{w}.{p}f}"


def make_result(n, q_scale=1.0, r_std=R_XY_STD):
    est_times, est_x, est_y, upd_xy, upd_log = run_ekf(events, n, q_scale, r_std)
    err_t, error = evaluate(est_times, est_x, est_y)
    used_t = upd_log[upd_log[:, 3] == 1.0, 0]
    ho_t, ho_error = evaluate(est_times, est_x, est_y, exclude_t=used_t)
    return {'n': n, 'est': (est_times, est_x, est_y), 'upd': upd_xy, 'upd_log': upd_log,
            'err_t': err_t, 'error': error, 'ho_t': ho_t, 'ho_error': ho_error,
            'ho_stats': stats(ho_error)}


results = {}
results['Без RTK'] = make_result(None)
for n in N_LIST:
    results[f'N={n}'] = make_result(n)

main_key = f'N={USE_EVERY_N}'
main = results[main_key]
base = results['Без RTK']

header = (f"{'Режим':<10}{'Принято':>9}{'Откл.':>7}{'Точек':>8}{'Период, с':>11}{'Средняя':>10}{'Медиана':>10}"
          f"{'P95':>10}{'Макс':>10}{'RMSE':>10}")
print("\n" + "=" * len(header))
print("Ошибка EKF в точках RTK, НЕ использованных в update (hold-out), м. При N=1 такой проверки нет")
print("=" * len(header))
print(header)
print("-" * len(header))
for key, r in results.items():
    s = r['ho_stats']
    lg = r['upd_log']
    acc = int(np.sum(lg[:, 3] == 1.0))
    rej = int(np.sum(lg[:, 3] == 0.0))
    period = f"{r['n'] / rtk_rate:.2f}" if r['n'] is not None else "-"
    print(f"{key:<10}{acc:>9}{rej:>7}{len(r['ho_error']):>8}{period:>11}{fmt(s['mean'], 10)}{fmt(s['median'], 10)}"
          f"{fmt(s['p95'], 10)}{fmt(s['max'], 10)}{fmt(s['rmse'], 10)}")
print("=" * len(header))

header_k = (f"{'Режим':<10}{'Невязка ср.':>13}{'Невязка мед.':>14}{'Невязка P95':>13}{'NIS ср.':>10}"
            f"{f'NIS<{GATE:.1f}, %':>12}{'Kxx, %':>9}{'Kyy, %':>9}{'Kθx':>9}{'Kθy':>9}")
print("\n" + "=" * len(header_k))
print("Невязка до update = ошибка прогноза относительно RTK перед коррекцией, м. Для согласованного фильтра NIS ср. ≈ 2")
print("Kxx, Kyy - диагональ матрицы Калмана; Kθx, Kθy - как RTK поправляет курс, рад/м")
print("=" * len(header_k))
print(header_k)
print("-" * len(header_k))
for key, r in results.items():
    if r['n'] is None:
        continue
    lg = r['upd_log']
    acc = lg[:, 3] == 1.0
    print(f"{key:<10}{np.mean(lg[:, 1]):>13.3f}{np.median(lg[:, 1]):>14.3f}{np.percentile(lg[:, 1], 95):>13.3f}"
          f"{np.mean(lg[:, 2]):>10.2f}{np.mean(lg[:, 2] <= GATE) * 100:>12.1f}"
          f"{np.mean(lg[acc, 4]) * 100:>9.1f}{np.mean(lg[acc, 5]) * 100:>9.1f}"
          f"{np.mean(lg[acc, 6]):>9.4f}{np.mean(lg[acc, 7]):>9.4f}")
print("=" * len(header_k))

print("\nМомент максимальной ошибки (hold-out):")
for key, r in results.items():
    if len(r['ho_error']) == 0:
        continue
    i = np.argmax(r['ho_error'])
    print(f"{key:<10}{r['ho_error'][i]:>8.3f} м при t = {(r['ho_t'][i] - t0) / 1e9:.1f} с")

sweep_header = f"{'Q scale':>9}{'σ_RTK, м':>10}{'hold ср.':>10}{'hold P95':>10}{'NIS ср.':>9}{'Откл., %':>10}"
print("\n" + "=" * len(sweep_header))
print(f"Совместная настройка Q и R для {main_key}: цель - NIS ср. ≈ 2 при минимальной hold-out ошибке")
print("=" * len(sweep_header))
print(sweep_header)
print("-" * len(sweep_header))
for q_scale in Q_SCALE_LIST:
    for r_std in R_STD_LIST:
        res = make_result(USE_EVERY_N, q_scale, r_std)
        lg = res['upd_log']
        print(f"{q_scale:>9.2f}{r_std:>10.3f}{fmt(res['ho_stats']['mean'], 10)}{fmt(res['ho_stats']['p95'], 10)}"
              f"{np.mean(lg[:, 2]):>9.2f}{np.mean(lg[:, 3] == 0.0) * 100:>10.1f}")
print("=" * len(sweep_header))

colors = {'Без RTK': 'gray', 'N=1': 'tab:green', 'N=5': 'tab:orange', 'N=10': 'tab:red', 'N=40': 'tab:blue'}
colors = {k: colors.get(k, 'tab:purple') for k in results}

plt.figure(figsize=(15, 11))

plt.subplot(2, 2, 1)
plt.plot(gt_x, gt_y, 'g-', linewidth=3, label='Ground Truth (RTK)')
plt.plot(base['est'][1], base['est'][2], '-', color='gray', linewidth=1.5, label='EKF без RTK')
plt.plot(main['est'][1], main['est'][2], 'b-', linewidth=2, label=f'EKF ({main_key})')
plt.plot(main['upd'][:, 0], main['upd'][:, 1], 'k.', markersize=6, label='Точки update')

plt.xlabel('X (м)')
plt.ylabel('Y (м)')
plt.title(f'Сравнение траекторий')
plt.legend()
plt.grid(True)
plt.axis('equal')

plt.subplot(2, 2, 2)
plt.plot((base['ho_t'] - t0) / 1e9, base['ho_error'], '-', color='gray', linewidth=1.5,
         label=f"Без RTK (средняя: {base['ho_stats']['mean']:.3f} м)")
plt.plot((main['ho_t'] - t0) / 1e9, main['ho_error'], 'r-', linewidth=1.5,
         label=f"{main_key} (средняя: {main['ho_stats']['mean']:.3f} м)")
plt.xlabel('Время (с)')
plt.ylabel('Ошибка (м)')
plt.title(f"Ошибка EKF во времени, hold-out\n(макс: {main['ho_stats']['max']:.3f} м, P95: {main['ho_stats']['p95']:.3f} м)")
plt.legend()
plt.grid(True)

plt.subplot(2, 2, 3)
n_hold = [n for n in N_LIST if len(results[f'N={n}']['ho_error']) > 0]
x_pos = np.arange(len(n_hold))
for name, label, style in [('mean', 'Средняя', 'o-'), ('median', 'Медиана', 's-'),
                           ('p95', 'P95', '^-'), ('max', 'Максимальная', 'v-')]:
    vals = [results[f'N={n}']['ho_stats'][name] for n in n_hold]
    plt.plot(x_pos, vals, style, linewidth=2, label=label)
plt.axhline(base['ho_stats']['mean'], color='gray', linestyle='--', label='Средняя без RTK')
plt.yscale('log')
plt.xticks(x_pos, [f'N={n}\n({n / rtk_rate:.1f} с)' for n in n_hold])
plt.xlabel('Прореживание RTK (период между update)')
plt.ylabel('Ошибка (м)')
plt.title('Зависимость hold-out ошибки от частоты RTK')
plt.legend()
plt.grid(True)

plt.subplot(2, 2, 4)
plt.hist(main['ho_error'], bins=50, alpha=0.7, color='r', label=f'EKF {main_key}')
plt.axvline(main['ho_stats']['mean'], color='r', linestyle='--')
plt.axvline(main['ho_stats']['median'], color='k', linestyle=':')
plt.xlabel('Ошибка (м)')
plt.ylabel('Частота')
plt.title('Распределение hold-out ошибок')
plt.legend()
plt.grid(True)

plt.tight_layout()
# plt.savefig(Path("results") / f'citrus_ekf_res.png', dpi=150)

plt.figure(figsize=(16, 5.5))

plt.subplot(1, 3, 1)
for key, r in results.items():
    if r['n'] is None:
        continue
    lg = r['upd_log']
    plt.plot((lg[:, 0] - t0) / 1e9, lg[:, 1], '-', color=colors[key], linewidth=1,
             label=f"{key} (средняя: {np.mean(lg[:, 1]):.3f} м)")
plt.yscale('log')
plt.xlabel('Время (с)')
plt.ylabel('Невязка до коррекции (м)')
plt.title('Ошибка прогноза перед update')
plt.legend()
plt.grid(True)

plt.subplot(1, 3, 2)
for key, r in results.items():
    if r['n'] is None:
        continue
    lg = r['upd_log']
    plt.plot((lg[:, 0] - t0) / 1e9, lg[:, 2], '-', color=colors[key], linewidth=1,
             label=f"{key} (NIS ср.: {np.mean(lg[:, 2]):.2f})")
plt.axhline(GATE, color='k', linestyle='--', label=f'порог {GATE:.2f}')
plt.axhline(2, color='k', linestyle=':', label='ожидаемое среднее = 2')
plt.yscale('log')
plt.xlabel('Время (с)')
plt.ylabel('NIS')
plt.title('Согласованность фильтра (NIS)')
plt.legend()
plt.grid(True)

plt.subplot(1, 3, 3)
for key, r in results.items():
    if r['n'] is None:
        continue
    lg = r['upd_log']
    plt.plot((lg[:, 0] - t0) / 1e9, lg[:, 4] * 100, '-', color=colors[key], linewidth=1,
             label=f"{key} (Kxx ср.: {np.nanmean(lg[:, 4]) * 100:.1f} %)")
plt.xlabel('Время (с)')
plt.ylabel('Kxx (%)')
plt.title('Доля невязки, применяемая по x')
plt.legend()
plt.grid(True)

plt.tight_layout()
# plt.savefig(Path("results") / f'citrus_ekf_nis.png', dpi=150)
plt.show()