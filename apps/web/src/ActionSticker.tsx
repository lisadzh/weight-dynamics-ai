import { useEffect, useState } from "react";
import Icon from "./Icon";
export default function ActionSticker({ message }: { message: string }) {
  const [visible, setVisible] = useState(true);
  useEffect(() => { const timer = window.setTimeout(() => setVisible(false), 8000); return () => window.clearTimeout(timer); }, []);
  if (!visible) return null;
  return <aside className="action-sticker" aria-label="Запис збережено">
    <span className="sticker-mark"><Icon name="sprout" /></span><div><strong>Гарна робота!</strong><p>{message}</p></div>
    <button type="button" className="sticker-close" aria-label="Закрити повідомлення" onClick={() => setVisible(false)}>×</button>
  </aside>;
}
