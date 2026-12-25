N_POLES = 3
POLE_LENGTH = 0.5
POLE_MASS = 0.1
MAX_FORCE = 60.0
MAX_SPEED = 2.0
COLORS = ["0.2 0.5 0.9 1", "0.9 0.6 0.1 1", "0.2 0.8 0.3 1"]


def make_xml():
    opening, closing = "", ""
    for i in range(1, N_POLES + 1):
        z = 0.07 if i == 1 else POLE_LENGTH
        opening += f"""
        <body name="pole{i}" pos="0 0 {z}">
          <joint name="hinge{i}" type="hinge" axis="0 1 0" damping="0.002"/>
          <geom type="capsule" fromto="0 0 0  0 0 {POLE_LENGTH}" size="0.015" mass="{POLE_MASS}"
                contype="0" conaffinity="0" rgba="{COLORS[(i - 1) % len(COLORS)]}"/>"""
        closing += "\n        </body>"
    tip = f'\n          <site name="tip" pos="0 0 {POLE_LENGTH}" size="0.03" rgba="1 0.8 0 1"/>'

    return f"""
<mujoco model="three_pole_cart">
  <option timestep="0.002"/>
  <worldbody>
    <light pos="0 -2 4" dir="0 0.5 -1"/>
    <geom name="floor" type="plane" size="6 6 0.1" rgba="0.9 0.9 0.9 1"/>
    <geom name="rail" type="box" size="2.6 0.02 0.02" pos="0 0 1" contype="0" conaffinity="0" rgba="0.3 0.3 0.3 1"/>
    <body name="cart" pos="0 0 1">
      <joint name="slider" type="slide" axis="1 0 0" limited="true" range="-2.4 2.4" damping="0.1"/>
      <geom type="box" size="0.2 0.12 0.07" mass="1.0" contype="0" conaffinity="0" rgba="0.8 0.3 0.2 1"/>{opening}{tip}{closing}
    </body>
  </worldbody>
  <actuator>
    <velocity name="drive" joint="slider" kv="150" ctrllimited="true" ctrlrange="-{MAX_SPEED} {MAX_SPEED}"
              forcelimited="true" forcerange="-{MAX_FORCE} {MAX_FORCE}"/>
  </actuator>
</mujoco>
"""
