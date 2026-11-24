"""Русский пульт собственной четырёхпалой кисти.

Кнопки запрашивают действия, а runner применяет их между шагами PhysX.
Интерфейс не меняет позу кубика напрямую. Все ручные команды — цели суставов.
"""

from __future__ import annotations

import asyncio
import math
from typing import ClassVar

import numpy as np
import omni.kit.app
from omni import ui


class AnthroPanel:
    """Четыре пальца × четыре сустава, внутренние углы всегда в радианах."""

    _finger_names: ClassVar[dict[str, str]] = {
        "index": "Указательный",
        "middle": "Средний",
        "ring": "Безымянный",
        "thumb": "Большой палец",
    }

    def __init__(self, cfg, initial_joints, target_degrees=0.0, mode="demo"):
        self.cfg = cfg
        self.mode = mode
        self.target_degrees = float(np.clip(target_degrees, -10.0, 10.0))
        self.grip_force = float(getattr(cfg, "grip_force", 0.10))
        self.manual_joints = self._joints(initial_joints)
        self._measured_joints = self.manual_joints.copy()
        self._joint_models = []
        self._syncing = False
        self.paused = False
        self.auto_requested = False
        self.open_requested = False
        self.grasp_requested = False
        self.reset_requested = False
        self.stop_requested = False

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
        self.window = ui.Window("Кисть 16 DOF | с нуля", width=390, height=760)
        with self.window.frame:  # noqa: SIM117 — вложенность повторяет дерево UI.
            with ui.ScrollingFrame():
                with ui.VStack(spacing=5, height=0):
                    ui.Label("СОБСТВЕННАЯ КИСТЬ · 16 СУСТАВОВ", height=24)
                    ui.Label(
                        "Три параллельных пальца и встречный большой",
                        height=24,
                        word_wrap=True,
                    )
                    self.status = ui.Label("Инициализация…", height=174, word_wrap=True)
                    with ui.HStack(height=30, spacing=5):
                        ui.Button("Удержание", clicked_fn=self.request_auto)
                        ui.Button("Ручной", clicked_fn=self.request_manual)
                    self._slider(
                        "Поворот кубика, °",
                        -10,
                        10,
                        self.target_degrees,
                        self.set_target,
                    )
                    self._slider(
                        "Сжатие пальца, Н",
                        0.03,
                        0.30,
                        self.grip_force,
                        self.set_grip_force,
                    )
                    ui.Label(
                        "Большой палец компенсирует три остальных.",
                        height=24,
                        word_wrap=True,
                    )
                    ui.Separator(height=8)
                    for finger_index, finger in enumerate(cfg.fingers):
                        title = self._finger_names.get(finger.name, finger.name)
                        if finger.name == "thumb":
                            title += " · CMC / MCP / IP"
                            labels = (
                                "q0 · CMC отведение",
                                "q1 · CMC сгибание",
                                "q2 · MCP сгибание",
                                "q3 · IP сгибание",
                            )
                            tooltip = (
                                "Угол локального шарнира модели. Противопоставление "
                                "образуется совместным движением CMC и фаланг, "
                                "а не одним этим ползунком."
                            )
                        else:
                            labels = (
                                "q0 · MCP отведение",
                                "q1 · MCP сгибание",
                                "q2 · PIP сгибание",
                                "q3 · DIP сгибание",
                            )
                            tooltip = (
                                "Угол локального шарнира в градусах. Его ось "
                                "поворачивается вместе с родительским звеном; "
                                "это не неизменная ось мировой системы координат."
                            )
                        with ui.CollapsableFrame(title, collapsed=finger_index != 0):  # noqa: SIM117
                            with ui.VStack(spacing=3, height=0):
                                for joint in range(4):
                                    model = self._slider(
                                        labels[joint],
                                        math.degrees(finger.joint_limits[joint][0]),
                                        math.degrees(finger.joint_limits[joint][1]),
                                        math.degrees(self.manual_joints[finger_index, joint]),
                                        lambda value, f=finger_index, j=joint: self.set_joint(
                                            f, j, value
                                        ),
                                        tooltip=tooltip,
                                    )
                                    self._joint_models.append(model)
                    with ui.HStack(height=30, spacing=5):
                        ui.Button(
                            "Разжать",
                            clicked_fn=self.request_open,
                            tooltip="Открытая цель пальцев в ручном режиме.",
                        )
                        ui.Button(
                            "Схватить",
                            clicked_fn=self.request_grasp,
                            tooltip="Автоматический маршрут: согнуть и противопоставить большой палец, затем закрыть захват.",
                        )
                    with ui.HStack(height=30, spacing=5):
                        ui.Button("Пауза / продолжить", clicked_fn=self.toggle_pause)
                        ui.Button("Сброс", clicked_fn=self.request_reset)
                    ui.Button("Завершить", height=30, clicked_fn=self.request_stop)
                    ui.Label(
                        "Ползунки показывают градусы; в расчётах — радианы.\n"
                        "Изменение сустава включает ручной режим.\n"
                        "«Схватить» запускает автоматический маршрут.",
                        height=62,
                        word_wrap=True,
                    )
        asyncio.ensure_future(self._dock())

    def _joints(self, values):
        values = np.asarray(values, dtype=float)
        shape = (len(self.cfg.fingers), 4)
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError(f"Нужны конечные углы суставов с формой {shape}.")
        return values.copy()

    def _slider(self, label, minimum, maximum, initial, callback, tooltip=""):
        model = ui.SimpleFloatModel(float(initial))
        with ui.HStack(height=27, spacing=4):
            ui.Label(label, width=165, tooltip=tooltip)
            ui.FloatSlider(model=model, min=float(minimum), max=float(maximum), tooltip=tooltip)
            ui.FloatField(model=model, width=54, precision=2, tooltip=tooltip)
        model.add_value_changed_fn(lambda value: callback(value.as_float))
        return model

    async def _dock(self):
        for _ in range(3):
            await omni.kit.app.get_app().next_update_async()
        panel = ui.Workspace.get_window(self.window.title)
        stage = ui.Workspace.get_window("Stage")
        if panel and stage:
            panel.dock_in(stage, ui.DockPosition.SAME, 1)
            panel.focus()

    def _write_joint_models(self, joints):
        # Программная синхронизация ползунков не является ручным действием.
        # Без этого флага обновление UI само переключило бы АВТО в РУЧНОЙ.
        self._syncing = True
        try:
            for model, value in zip(self._joint_models, joints.flat):
                model.set_value(math.degrees(float(value)))
        finally:
            self._syncing = False

    def sync_joint_display(self, joints):
        """Передавайте реальные q из PhysX; при ручном режиме цели не затираются."""
        self._measured_joints = self._joints(joints)
        if self.mode != "manual":
            self.manual_joints = self._measured_joints.copy()
            self._write_joint_models(self.manual_joints)

    def set_manual_pose(self, joints):
        """Полная ручная цель, например результат кнопки «Разжать»."""
        self.manual_joints = self._joints(joints)
        self._write_joint_models(self.manual_joints)
        self.mode = "manual"

    def request_manual(self):
        # Переход из автоматического режима начинается с реальной позы.
        # Иначе неактуальные старые ползунки могли бы резко переставить пальцы.
        self.set_manual_pose(self._measured_joints)

    def set_joint(self, finger, joint, degrees):
        if self._syncing:
            return
        if self.mode != "manual":
            self.manual_joints = self._measured_joints.copy()
        limits = self.cfg.fingers[finger].joint_limits[joint]
        self.manual_joints[finger, joint] = np.clip(math.radians(degrees), *limits)
        self.mode = "manual"
        self._write_joint_models(self.manual_joints)

    def request_auto(self):
        self.mode = "demo"
        self.auto_requested = True

    def set_target(self, value):
        self.target_degrees = float(np.clip(value, -10, 10))

    def set_grip_force(self, value):
        self.grip_force = float(np.clip(value, 0.03, 0.30))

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

    def update(self, yaw, error, phase, forces, retained, tilt=None, thumb_opposition=None):
        values = np.asarray(forces, dtype=float)
        finger_forces = None
        if values.ndim == 0:
            total_force = abs(float(values))
        elif values.ndim == 1:
            total_force = float(np.abs(values).sum())
            if len(values) == len(self.cfg.fingers):
                finger_forces = np.abs(values)
        else:
            magnitudes = np.linalg.norm(values, axis=-1)
            total_force = float(magnitudes.sum())
            if magnitudes.shape == (len(self.cfg.fingers),):
                finger_forces = magnitudes
        # Сумма не позволяет понять, есть ли встречный контакт большого пальца.
        # Поэтому показываем четыре отдельные силы в том же порядке, что cfg.
        per_finger = (
            {finger.name: float(force) for finger, force in zip(self.cfg.fingers, finger_forces)}
            if finger_forces is not None
            else {}
        )

        def force_text(name):
            return f"{per_finger[name]:.2f}" if name in per_finger else "—"

        tilt_text = (
            "Наклон: нет данных"
            if tilt is None
            else f"Наклон: {math.degrees(tilt):.1f}° (критерий <15°)"
        )
        # Это только направление реальных подушечек. Наличие захвата отдельно
        # проверяется контактными силами, а не близостью или ориентацией сфер.
        if thumb_opposition is None:
            opposition_text = "Подушечки навстречу: нет данных"
        else:
            opposition_text = (
                "Подушечки навстречу: да"
                if float(thumb_opposition) > 0.8
                else "Подушечки навстречу: нет"
            )
        mode = "ПАУЗА" if self.paused else ("РУЧНОЙ" if self.mode == "manual" else "АВТО")
        phases = {
            "preshape": "предварительное сгибание",
            "opposition": "противопоставление",
            "approach": "подведение",
            "grasp": "захват",
            "hold": "удержание",
            "rotate": "поворот",
            "manual": "ручной режим",
            "pause": "пауза",
        }
        self.status.text = (
            f"{mode} · {phases.get(phase, phase)}\n"
            f"Угол кубика: {math.degrees(yaw):.1f}° · ошибка: {math.degrees(error):.1f}°\n"
            f"{tilt_text}\n"
            f"{opposition_text}\n"
            f"Нормальные контакты, Н · сумма {total_force:.2f}\n"
            f"Указ. {force_text('index')} · Средн. {force_text('middle')}\n"
            f"Безым. {force_text('ring')} · Большой {force_text('thumb')}\n"
            f"{'Кубик в рабочей области' if retained else 'Кубик потерян — нажмите «Сброс»'}"
        )
