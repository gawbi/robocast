"""스크립트 전문가: 컨베이어 추종 집기를 하는, 학습하지 않은 제어기.

강화학습 전문가(results/conveyor/policy.pt) 대신 시연을 만드는 데 쓴다. 실제 컨베이어 추종 집기 설비처럼
상품 위로 따라붙고, 정렬되면 내려가고, 손가락 사이에 들어오면 닫고, 잡히면 들어 목표로 옮긴다.

판단을 기억하는 내부 상태가 없다. 할 일은 지금의 상태(관절 각도와 속도, 상품 위치, 목표 위치)만 보고 정한다.
(직전 스텝의 관절 각도 하나만 들고 있는데, 관절 속도를 구하는 데만 쓴다. joint_velocity() 참고.)
그래서 학생 정책이 굴린 궤적의 어느 상태에서든 답을 달 수 있고(DAgger), 학생은 관측만으로 같은 판단을 배울 수 있다.
컨베이어 속도(0.2 m/s)는 아는 값으로 둔다(실제 설비는 엔코더로 읽는다).

제어 법칙
  1. 손끝 속도 명령 v = 앞먹임(받침대 속도) + 비례 이득 x 위치 오차 (크기 제한).
  2. 감쇠 최소제곱 역기구학으로 관절 속도 명령 qd_ref 를 얻는다. 남는 자유도는 기본 자세 쪽으로 당긴다.
  3. 환경의 동작은 관절 목표 각도이고 구동기는 무른 PD(강성 80, 감쇠 4)다. 목표 각도를
       q_t = q + (중력 보상 + M (qd_ref - qd) / TAU_V + D qd_ref) / K + LEAD x qd_ref
     로 내면 관절에 걸리는 힘이 (M / TAU_V + D)(qd_ref - qd) 가 되어 속도 추종 제어가 된다(M 은 관성 행렬).
     관성이 큰 움직임은 시상수 TAU_V 로, 손목처럼 관성이 작은 움직임은 구동기의 감쇠로 속도를 따라간다.
     관성 행렬의 대각만 쓰면 안 된다. 어깨의 두 관절이 서로 반대로 도는 움직임은 관성이 아주 작아서 발산한다(처음에 그렇게 했다가 고쳤다).
     LEAD 는 제어 주기 안에서 구동기의 스프링이 되당기는 몫을 메우는 값이다.

쓰는 법 (Isaac Sim 앱을 띄운 뒤에 불러온다)
  expert = ScriptedExpert(env);  action = expert(obs)   # obs 는 쓰지 않는다. 환경의 지금 상태를 직접 읽는다
"""
from __future__ import annotations

import math

import torch

import isaaclab.utils.math as mu

DEFAULTS = dict(
    v_belt=0.2,  # 받침대 속도 (m/s, +y)
    lam=5.0,  # 위치 오차 -> 속도 (1/s)
    v_max=0.5,  # 따라붙는 속도 제한 (m/s, 받침대 기준 상대 속도)
    lam_r=5.0,  # 자세 오차 -> 각속도 (1/s)
    w_max=2.5,  # 각속도 제한 (rad/s)
    lam_g=4.0,  # 목표로 옮길 때의 이득 (1/s)
    v_max_g=0.5,  # 목표로 옮길 때의 속도 제한 (m/s)
    v_lift=0.25,  # 잡은 직후 들어 올리는 속도 (m/s)
    hover=0.10,  # 따라붙는 동안 상품 중심 위로 띄우는 높이 (m)
    zg=0.0,  # 잡을 때 손끝(TCP)과 상품 중심의 높이 차 (m)
    z_aim=-0.005,  # 내려갈 때 겨누는 높이(상품 중심 기준). 조금 아래를 겨눠야 잡는 높이에 빨리 닿는다
    r0=0.008,  # 이 안으로 정렬되면 끝까지 내려간다 (m)
    k_f=6.0,  # 정렬 오차 1m 당 띄우는 높이 (깔때기의 기울기)
    y_w=0.6,  # 진행 방향(y) 오차의 가중. 손가락을 x 방향으로 닫으므로 y 오차에는 덜 민감하다
    k_rot=0.4,  # 자세 오차 1rad 당 띄우는 높이
    box=(0.012, 0.020, 0.006),  # 닫기 시작하는 조건: 손끝 기준 상품 중심의 x, y, z 오차 (m)
    w_lo=0.040, w_hi=0.052,  # 손가락 벌림이 이 사이에서 멈춰 있으면 상품을 문 것 (상품 폭 0.048m)
    grip_r=0.03,  # 문 상태로 보는 손끝-상품 거리 (m)
    z_on=0.049,  # 받침대 위에 놓인 상품 중심의 높이 (m)
    z_free=0.03,  # 이만큼 들리면 받침대 따라가기를 끝내고 목표로 간다 (m)
    tau_v=0.06,  # 관절 속도 추종 시상수 (s)
    lead=0.015,  # 목표 각도를 속도 명령 방향으로 앞당기는 시간 (s). 제어 주기 0.02초의 3/4
    dls=0.05,  # 감쇠 최소제곱의 감쇠
    k_null=1.0,  # 기본 자세로 당기는 이득 (1/s)
)


def _clip_norm(v, vmax):
    n = v.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    return v * (n.clamp_max(vmax) / n)


class ScriptedExpert:
    def __init__(self, env, **over):
        e = getattr(env, "unwrapped", env)
        self.e, self.p = e, {**DEFAULTS, **over}
        self.robot, self.obj, self.ee = e.scene["robot"], e.scene["object"], e.scene["ee_frame"]
        self.arm = e.action_manager.get_term("arm_action")
        ids = self.arm._joint_ids
        self.ids = list(range(self.robot.num_joints))[ids] if isinstance(ids, slice) else list(ids)
        self.na = len(self.ids)
        self.hand = self.robot.find_bodies("panda_hand")[0][0]
        self.fing = self.robot.find_joints("panda_finger_joint.*")[0]
        self.act_dim = e.action_manager.total_action_dim
        dev = e.device
        # 손은 아래를 보고 손가락은 x 방향으로 닫는다: 손의 x축 = 세계 +y, y축(손가락이 움직이는 축) = 세계 +x, z축 = 세계 -z
        rot = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], device=dev)
        self.q_des = mu.quat_from_matrix(rot.unsqueeze(0)).repeat(e.num_envs, 1)
        self.q_nom = self.robot.data.default_joint_pos[:, self.ids].clone()
        self.q_nom[:, -1] -= math.pi / 2  # 손목을 90도 돌린 자세
        self.eye = torch.eye(self.na, device=dev).unsqueeze(0)
        self.eye6 = torch.eye(6, device=dev).unsqueeze(0)
        self.mg = self.obj.root_physx_view.get_masses().to(dev).view(-1, 1) * 9.81  # 상품 무게 (N)
        self._q_prev, self._qd, self._step = None, None, -1
        self.info = {}

    def goal(self):
        """목표 위치(환경 원점 기준). 명령은 로봇 베이스 기준이다."""
        cmd = self.e.command_manager.get_command("object_pose")
        g, _ = mu.combine_frame_transforms(self.robot.data.root_pos_w, self.robot.data.root_quat_w, cmd[:, :3])
        return g - self.e.scene.env_origins

    def tcp_jacobian(self):
        """손끝(TCP)의 야코비안 (N, 6, 팔 관절 수), 세계 좌표.
        PhysX 가 주는 것은 손 몸체 무게중심의 것이다(J qd 를 몸체 속도와 견줘 확인했다). 무게중심에서 손끝까지의 팔 길이를 더한다."""
        jac = self.robot.root_physx_view.get_jacobians()[:, self.hand - 1][:, :, self.ids].clone()
        r = self.ee.data.target_pos_w[:, 0] - self.robot.data.body_com_pos_w[:, self.hand]
        jac[:, :3] += torch.bmm(-mu.skew_symmetric_matrix(r), jac[:, 3:])
        return jac

    def gravity_torque(self):
        """팔 자체의 무게를 버티는 관절 힘. 링크마다 (무게중심 야코비안의 z 행) x 무게 를 더한 값과 같다(견줘서 확인했다)."""
        return self.robot.root_physx_view.get_gravity_compensation_forces()[:, self.ids]

    def joint_velocity(self):
        """관절 속도 = 직전 제어 스텝과의 각도 차 / 제어 주기.
        시뮬레이터가 주는 joint_vel 은 쓰지 않는다. 팔이 멈춰 있을 때도 0 이 아니다(각도는 스텝당 0.00002rad 변하는데
        속도는 0.1rad/s 로 나왔다). 그 값으로 감속 힘을 계산하면 멈춘 자리에서 손끝 기준 4N 쯤 아래로 미는 셈이 되어
        목표보다 1.5cm 쯤 처진 채 멈춘다. 리셋 직후에는 0 으로 둔다."""
        e = self.e
        q = self.robot.data.joint_pos[:, self.ids]
        if self._step != e.common_step_counter:  # 같은 스텝에 두 번 불리면 앞의 값을 그대로 쓴다
            fresh = e.episode_length_buf == 0
            if self._q_prev is None:
                self._qd = torch.zeros_like(q)
            else:
                self._qd = torch.where(fresh.unsqueeze(1), torch.zeros_like(q), (q - self._q_prev) / e.step_dt)
            self._q_prev, self._step = q.clone(), e.common_step_counter
        return self._qd

    def servo(self, v, om, loaded):
        """손끝 속도 명령 (v, om) 을 관절 목표 각도로 바꾼다. loaded 인 환경은 상품 무게를 중력 보상에 더한다."""
        p, robot = self.p, self.robot
        q, qd = robot.data.joint_pos[:, self.ids], self.joint_velocity()
        # 역기구학 (감쇠 최소제곱) + 남는 자유도는 기본 자세로
        jac = self.tcp_jacobian()
        jt = jac.transpose(1, 2)
        pinv = torch.bmm(jt, torch.linalg.inv(torch.bmm(jac, jt) + (p["dls"] ** 2) * self.eye6))
        qd_ref = torch.bmm(pinv, torch.cat([v, om], dim=1).unsqueeze(2)).squeeze(2)
        # 자세 유지 항은 감쇠 없는 사영으로 넣는다. 감쇠한 역행렬로 사영하면 이 항이 손끝을 조금 밀어서 목표에서 3mm 쯤 어긋난 채 멈춘다
        null = self.eye - torch.bmm(jt, torch.linalg.solve(torch.bmm(jac, jt) + 1e-6 * self.eye6, jac))
        qd_ref = qd_ref + torch.bmm(null, (p["k_null"] * (self.q_nom - q)).unsqueeze(2)).squeeze(2)
        # 관절 목표 각도로 바꾸기
        K, D = robot.data.joint_stiffness[:, self.ids], robot.data.joint_damping[:, self.ids]
        grav = self.gravity_torque()
        zero = torch.zeros_like(self.mg)
        payload = torch.bmm(jt[:, :, :3], torch.cat([zero, zero, self.mg], 1).unsqueeze(2)).squeeze(2)
        grav = grav + torch.where(loaded.unsqueeze(1), payload, torch.zeros_like(payload))
        mass = robot.root_physx_view.get_generalized_mass_matrices()[:, self.ids][:, :, self.ids]
        tau = torch.bmm(mass, ((qd_ref - qd) / p["tau_v"]).unsqueeze(2)).squeeze(2)
        self.info = dict(qd_ref=qd_ref, jac=jac)
        return q + (grav + tau + D * qd_ref) / K + p["lead"] * qd_ref

    def __call__(self, obs=None):
        p, e, robot = self.p, self.e, self.robot
        org = e.scene.env_origins
        p_e, quat_e = self.ee.data.target_pos_w[:, 0] - org, self.ee.data.target_quat_w[:, 0]
        p_o = self.obj.data.root_pos_w[:, :3] - org
        w = robot.data.joint_pos[:, self.fing].sum(1)
        d = p_o - p_e  # 손끝에서 본 상품 중심
        _, e_rot = mu.compute_pose_error(p_e, quat_e, p_e, self.q_des, rot_error_type="axis_angle")
        rot_n = e_rot.norm(dim=1)

        # 판단 (지금 상태만 본다)
        bx, by, bz = p["box"]
        in_box = (d[:, 0].abs() < bx) & (d[:, 1].abs() < by) & ((d[:, 2] + p["zg"]).abs() < bz)
        gripping = (w > p["w_lo"]) & (w < p["w_hi"]) & (d.abs().max(dim=1).values < p["grip_r"])
        close = in_box | gripping

        # 따라붙기: 정렬될수록 낮아지는 깔때기. 닫는 중에는 잡는 높이를 지킨다
        rho = torch.sqrt(d[:, 0] ** 2 + (p["y_w"] * d[:, 1]) ** 2)
        z_off = torch.maximum((p["k_f"] * (rho - p["r0"])).clamp(0.0, p["hover"]),
                              (p["k_rot"] * (rot_n - 0.1)).clamp(0.0, p["hover"]))
        tgt = p_o.clone()
        tgt[:, 2] += torch.where(in_box, torch.full_like(z_off, p["zg"]), p["z_aim"] + z_off)
        v_track = _clip_norm(p["lam"] * (tgt - p_e), p["v_max"])
        v_track[:, 1] += p["v_belt"]

        # 옮기기: 받침대에서 떨어질 때까지는 받침대를 따라가며 들고, 그 뒤 목표로 간다
        s = ((p_o[:, 2] - p["z_on"] - 0.006) / p["z_free"]).clamp(0.0, 1.0).unsqueeze(1)
        v_goal = _clip_norm(p["lam_g"] * (self.goal() - p_o), p["v_max_g"])
        v_lift = torch.zeros_like(v_goal)
        v_lift[:, 1], v_lift[:, 2] = p["v_belt"], p["v_lift"]
        v_carry = s * v_goal + (1.0 - s) * v_lift

        v = torch.where(gripping.unsqueeze(1), v_carry, v_track)
        om = _clip_norm(p["lam_r"] * e_rot, p["w_max"])

        q_t = self.servo(v, om, gripping)

        act = torch.zeros(e.num_envs, self.act_dim, device=e.device)
        act[:, : self.na] = (q_t - self.arm._offset) / self.arm._scale
        act[:, self.na:] = torch.where(close, -1.0, 1.0).unsqueeze(1)  # 그리퍼: 음수 = 닫기
        self.info.update(d=d, w=w, in_box=in_box, gripping=gripping, rot=rot_n, z_off=z_off, s=s.squeeze(1), p_e=p_e, p_o=p_o)
        return act
