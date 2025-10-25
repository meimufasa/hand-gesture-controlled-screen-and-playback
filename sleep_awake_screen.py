import screen_brightness_control as sbc
import keyboard
def turn_screen_off():
    sbc.set_brightness(0)  # dim to 0%
    keyboard.send('play/pause media')

def turn_screen_on():
    sbc.set_brightness(40)  # restore brightness
    keyboard.send('play/pause media')

def preprocess_hand_landmarks(df):

  wrist_x, wrist_y = df['x1'],df['y1']
  mid_x, mid_y = df['x13'], df['y13']

  df_processed = df.copy()

  for i in range(1,22):
    df_processed[f"x{i}"] = (df[f'x{i}'] - wrist_x)/ (abs(mid_x) + abs(mid_y))
    df_processed[f'y{i}'] = (df[f'y{i}']) - wrist_y/ (abs(mid_x) + abs(mid_y))

  return df_processed
