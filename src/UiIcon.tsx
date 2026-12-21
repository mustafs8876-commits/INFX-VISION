import type { CSSProperties } from 'react';

const ICONS: Record<string, string> = {
  scan: 'scan.svg',
  camera: 'camera.svg',
  cameraOff: 'camera-slash.svg',
  settings: 'gear.svg',
  radar: 'crosshair.svg',
  crosshair: 'crosshair.svg',
  activity: 'scan.svg',
  shield: 'shield-check.svg',
  layers: 'stack.svg',
  video: 'video-camera.svg',
  expand: 'arrows-out.svg',
  cursor: 'cursor.svg',
  sparkle: 'sparkle.svg',
  cpu: 'cpu.svg',
  eye: 'eye.svg',
  help: 'question.svg',
  chevron: 'caret-down.svg',
  close: 'x.svg',
  target: 'crosshair.svg',
  randomHome: '../random/1_home-minus.svg',
  randomTree: '../random/2_christmas-tree.svg',
  randomSelection: '../random/3_selection-bold.svg',
  randomHospital: '../random/4_hospital.svg',
  randomCar: '../random/5_car-bold.svg',
};

type Props = {
  name: keyof typeof ICONS;
  size?: number;
};

export default function UiIcon({ name, size = 18 }: Props) {
  const style: CSSProperties = {
    display: 'inline-block',
    flex: '0 0 auto',
    width: size,
    height: size,
    backgroundColor: 'currentColor',
    WebkitMaskImage: `url(/icons/ui/${ICONS[name]})`,
    maskImage: `url(/icons/ui/${ICONS[name]})`,
    WebkitMaskRepeat: 'no-repeat',
    maskRepeat: 'no-repeat',
    WebkitMaskPosition: 'center',
    maskPosition: 'center',
    WebkitMaskSize: 'contain',
    maskSize: 'contain',
  };

  return <span aria-hidden="true" style={style} />;
}