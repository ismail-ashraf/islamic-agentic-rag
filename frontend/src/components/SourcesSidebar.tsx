import type { NormalizedSource } from "../types";

interface Props {
  sources: NormalizedSource[];
  activeIndex: number | null;
  onSelect: (index: number) => void;
}

export function SourcesSidebar({ sources, activeIndex, onSelect }: Props) {
  return (
    <aside className="w-full lg:w-[360px] shrink-0 border-t lg:border-t-0 lg:border-r border-[#d9d2c5] bg-[#fbfaf7] p-4 overflow-y-auto">
      <div className="flex items-center justify-between mb-3">
        <h2 className="text-sm font-bold text-[#0f3d32]">المصادر المرتبطة</h2>
        <span className="text-xs px-2 py-0.5 rounded-full bg-[#efe8d8] text-[#7a5b1e]">
          {sources.length}
        </span>
      </div>

      {sources.length === 0 ? (
        <p className="text-xs text-[#5d6d67] leading-6">
          ستظهر هنا كروت الآيات ومقاطع كتاب قصص الأنبياء المرتبطة بأرقام [1] [2] فور وصول الإجابة.
        </p>
      ) : (
        <div className="space-y-3">
          {sources.map((src) => {
            const isActive = activeIndex === src.index;
            const isQuran = src.kind === "quran";
            return (
              <button
                key={src.index}
                type="button"
                onClick={() => onSelect(src.index)}
                className={`w-full text-right rounded-xl p-3.5 border transition cursor-pointer ${
                  isActive
                    ? "border-[#b6892d] bg-[#fdf7ea] ring-2 ring-[#d4a843]/40"
                    : isQuran
                      ? "border-[#d8c392] bg-[#fefcf6] hover:border-[#b6892d]"
                      : "border-[#d7dfd9] bg-white hover:border-[#0f3d32]"
                }`}
              >
                <div className="flex items-center justify-between gap-2 mb-1.5">
                  <span className="text-xs font-bold text-[#0f3d32]">{src.title}</span>
                  <span className="text-[11px] font-semibold px-2 py-0.5 rounded bg-[#0f3d32] text-[#f7f4ec]">
                    [{src.index}]
                  </span>
                </div>
                <div className="text-[11px] text-[#7a5b1e] mb-2">{src.subtitle}</div>
                <p className="text-xs text-[#263530] leading-6 line-clamp-5">{src.body}</p>
              </button>
            );
          })}
        </div>
      )}
    </aside>
  );
}
