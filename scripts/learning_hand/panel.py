"""Пульт для экспериментов. UI запрашивает изменения, а runner применяет их.

Обработчик кнопки не должен внезапно сбрасывать PhysX посреди физического
подшага. Поэтому кнопки только выставляют флаги, проверяемые между шагами.
"""

import asyncio
import math

import numpy as np
import omni.kit.app
import omni.ui as ui


class LearningPanel:
    def __init__(self, cfg, initial_joints, target_degrees, mode, controller_name="balanced"):
        self.mode = mode
        self.angle_limit = cfg.angle_limit_degrees
        self.target_degrees = target_degrees
        self.manual_joints = np.array(initial_joints, dtype=float)
        self.joint_limits = np.asarray(cfg.joint_limits)
        self._syncing_joints = False
        self.grip_mm = 1000 * cfg.grip_penetration
        self.yaw_gain = 0.45
        self.grip_force = cfg.grip_force
        self.yaw_stiffness = cfg.yaw_stiffness
        self.paused = False
        self.reset_requested = False
        self.open_requested = False
        self.grasp_requested = False
        self.auto_requested = False
        self.stop_requested = False
        self._joint_models = []
        for title in (
            "Simulation Settings",
            "Content",
            "Console",
            "Property",
            "Semantics Schema Editor",
        ):
            window = ui.Workspace.get_window(title)
            if window:
                window.visible = False
        self.window = ui.Window("Учебная кисть | с нуля", width=380, height=680)
        with self.window.frame:
            with ui.ScrollingFrame():
                with ui.VStack(spacing=5, height=0):
                    ui.Label("ТРИ ПАЛЬЦА · ШЕСТЬ СУСТАВОВ", height=24)
                    ui.Label("Куб на ладони: поворот вокруг Z", height=22)
                    self.status = ui.Label("Инициализация…", height=100, word_wrap=True)
                    with ui.HStack(height=30, spacing=5):
                        ui.Button("Автоконтроллер", clicked_fn=self.request_auto)
                        ui.Button("Ручной режим", clicked_fn=lambda: self.set_mode("manual"))
                    self._slider(
                        "Цель, градусы",
                        -self.angle_limit,
                        self.angle_limit,
                        target_degrees,
                        self.set_target,
                    )
                    if controller_name == "balanced":
                        self._slider("Сжатие, Н", 0.05, 1, self.grip_force, self.set_grip_force)
                        self._slider(
                            "Поворот, Н·м/рад",
                            0.005,
                            0.08,
                            self.yaw_stiffness,
                            self.set_yaw_stiffness,
                        )
                    else:
                        self._slider("Преднатяг, мм", 0, 3, self.grip_mm, self.set_grip)
                        self._slider("Коэфф. поворота", 0.05, 0.9, self.yaw_gain, self.set_yaw_gain)
                    ui.Separator(height=10)
                    ui.Label("Суставы: градусы, локально к основанию", height=22)
                    for finger in range(cfg.finger_count):
                        for joint in range(2):
                            model = self._slider(
                                f"Палец {finger + 1}, q{joint}",
                                math.degrees(cfg.joint_limits[joint][0]),
                                math.degrees(cfg.joint_limits[joint][1]),
                                math.degrees(initial_joints[finger, joint]),
                                lambda value, f=finger, j=joint: self.set_joint(f, j, value),
                            )
                            self._joint_models.append(model)
                    with ui.HStack(height=30, spacing=5):
                        ui.Button("Разжать", clicked_fn=self.request_open)
                        ui.Button("Схватить", clicked_fn=self.request_grasp)
                    with ui.HStack(height=30, spacing=5):
                        ui.Button("Пауза / продолжить", clicked_fn=self.toggle_pause)
                        ui.Button("Сбросить сцену", clicked_fn=self.request_reset)
                    ui.Button("Завершить и сохранить", height=30, clicked_fn=self.request_stop)
                    ui.Label(
                        "Двигайте ползунки, наблюдайте контакты.\n"
                        "Изменение ползунка сустава включает ручной режим.",
                        height=42,
                    )
        asyncio.ensure_future(self._dock())

    def _slider(self, label, minimum, maximum, initial, callback):
        model = ui.SimpleFloatModel(float(initial))
        with ui.HStack(height=26, spacing=4):
            ui.Label(label, width=145)
            ui.FloatSlider(model=model, min=float(minimum), max=float(maximum))
            ui.FloatField(model=model, width=54, precision=2)
        # Модель создаётся с начальным значением ДО регистрации callback:
        # построение интерфейса не должно само переключать режим управления.
        model.add_value_changed_fn(lambda value: callback(value.as_float))
        return model

    async def _dock(self):
        for _ in range(3):
            await omni.kit.app.get_app().next_update_async()
        window = ui.Workspace.get_window(self.window.title)
        stage = ui.Workspace.get_window("Stage")
        if window and stage:
            window.dock_in(stage, ui.DockPosition.SAME, 1)
            window.focus()

    def set_mode(self, mode):
        self.mode = mode

    def request_auto(self):
        self.mode = "demo"
        self.auto_requested = True

    def set_target(self, value):
        self.target_degrees = float(np.clip(value, -self.angle_limit, self.angle_limit))

    def set_grip(self, value):
        self.grip_mm = float(np.clip(value, 0, 3))

    def set_yaw_gain(self, value):
        self.yaw_gain = float(np.clip(value, 0.05, 0.9))

    def set_grip_force(self, value):
        self.grip_force = float(np.clip(value, 0.05, 1))

    def set_yaw_stiffness(self, value):
        self.yaw_stiffness = float(np.clip(value, 0.005, 0.08))

    def set_joint(self, finger, joint, degrees):
        if self._syncing_joints:
            return
        self.manual_joints[finger, joint] = np.clip(
            math.radians(degrees), *self.joint_limits[joint]
        )
        self.mode = "manual"

    def sync_joint_display(self, joints):
        """В авто показываем измеренные углы, не генерируя ручные команды."""
        self._syncing_joints = True
        try:
            self.manual_joints = np.array(joints, dtype=float)
            for model, value in zip(self._joint_models, joints.flat):
                model.set_value(math.degrees(value))
        finally:
            self._syncing_joints = False

    def request_open(self):
        self.open_requested = True

    def request_grasp(self):
        self.grasp_requested = True

    def request_reset(self):
        self.reset_requested = True

    def request_stop(self):
        self.stop_requested = True

    def toggle_pause(self):
        self.paused = not self.paused

    def set_manual_pose(self, joints):
        self.manual_joints = np.asarray(joints, dtype=float).copy()
        # Изменение моделей вызовет set_joint: для этой операции это как раз
        # желаемо, потому что «Разжать»/«Схватить» — ручные команды пальцам.
        for model, value in zip(self._joint_models, joints.flat):
            model.set_value(math.degrees(value))
        self.mode = "manual"

    def update(self, yaw, error, phase, contact_force, retained, limited=False):
        state = "ПАУЗА" if self.paused else ("АВТО" if self.mode == "demo" else "РУЧНОЙ")
        self.status.text = (
            f"Режим: {state} · этап: {phase}\n"
            f"Угол куба: {math.degrees(yaw):.1f}° · ошибка: {math.degrees(error):.1f}°\n"
            f"Контакты пальцев: {contact_force:.2f} Н\n"
            f"{'Куб на ладони' if retained else 'Куб потерян — сбросьте сцену'}"
            + ("\nЦель ограничена рабочей областью захвата" if limited else "")
        )
