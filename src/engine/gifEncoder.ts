/**
 * Pure TypeScript GIF89a animated image encoder with LZW compression.
 * Generates real, valid animated .gif binaries from canvas ImageData frames.
 */

const PALETTE_RGB: [number, number, number][] = [
  [255, 255, 255], // 0: White
  [248, 250, 252], // 1: Slate 50
  [241, 245, 249], // 2: Slate 100
  [226, 232, 240], // 3: Slate 200
  [203, 213, 225], // 4: Slate 300
  [148, 163, 184], // 5: Slate 400
  [100, 116, 139], // 6: Slate 500
  [71, 85, 105],   // 7: Slate 600
  [15, 23, 42],    // 8: Slate 900 (ink)
  [30, 58, 138],   // 9: Dark Blue (context stroke)
  [59, 130, 246],  // 10: Blue 500 (anti-aliased context)
  [147, 197, 253], // 11: Blue 300
  [234, 88, 12],   // 12: Orange 600 (LSTM prediction)
  [249, 115, 22],  // 13: Orange 500
  [253, 186, 116], // 14: Orange 300
  [16, 185, 129],  // 15: Emerald 500 (ground truth)
  [110, 231, 183], // 16: Emerald 300
  [5, 150, 105],   // 17: Emerald 600
  [37, 99, 235],   // 18: Blue 600
  [191, 219, 254], // 19: Blue 200
  [254, 215, 170], // 20: Orange 200
  [167, 243, 208], // 21: Emerald 200
  [51, 65, 85],    // 22: Slate 700
  [30, 41, 59],    // 23: Slate 800
];

// Pad palette to 32 entries (2^5 = 32 color table)
while (PALETTE_RGB.length < 32) {
  PALETTE_RGB.push([255, 255, 255]);
}

function nearestColorIndex(r: number, g: number, b: number): number {
  // Fast path for white / slate-50
  if (r >= 253 && g >= 253 && b >= 253) return 0;
  if (r >= 246 && g >= 248 && b >= 250) return 1;

  let bestIdx = 0;
  let bestDist = Infinity;
  for (let i = 0; i < 24; i++) {
    const [pr, pg, pb] = PALETTE_RGB[i];
    const dr = r - pr;
    const dg = g - pg;
    const db = b - pb;
    const dist = dr * dr + dg * dg + db * db;
    if (dist < bestDist) {
      bestDist = dist;
      bestIdx = i;
      if (dist === 0) break;
    }
  }
  return bestIdx;
}

function lzwEncode(indices: Uint8Array, minCodeSize: number): number[] {
  const clearCode = 1 << minCodeSize;
  const eoiCode = clearCode + 1;

  let codeSize = minCodeSize + 1;
  let nextCode = eoiCode + 1;
  const maxDictSize = 4096;

  let dict = new Map<string, number>();
  const resetDict = () => {
    dict = new Map<string, number>();
    for (let i = 0; i < clearCode; i++) {
      dict.set(String.fromCharCode(i), i);
    }
    codeSize = minCodeSize + 1;
    nextCode = eoiCode + 1;
  };

  resetDict();

  const bytes: number[] = [];
  let bitBuffer = 0;
  let bitCount = 0;

  const emit = (code: number) => {
    bitBuffer |= code << bitCount;
    bitCount += codeSize;
    while (bitCount >= 8) {
      bytes.push(bitBuffer & 0xff);
      bitBuffer >>= 8;
      bitCount -= 8;
    }
  };

  emit(clearCode);
  let prefix = String.fromCharCode(indices[0]);

  for (let i = 1; i < indices.length; i++) {
    const ch = String.fromCharCode(indices[i]);
    const combined = prefix + ch;
    if (dict.has(combined)) {
      prefix = combined;
    } else {
      emit(dict.get(prefix)!);
      if (nextCode < maxDictSize) {
        dict.set(combined, nextCode++);
        if (nextCode > 1 << codeSize && codeSize < 12) {
          codeSize++;
        }
      } else {
        emit(clearCode);
        resetDict();
      }
      prefix = ch;
    }
  }

  emit(dict.get(prefix)!);
  emit(eoiCode);
  if (bitCount > 0) {
    bytes.push(bitBuffer & 0xff);
  }
  return bytes;
}

export interface GifFrame {
  imageData: ImageData;
  delayCs: number; // Delay in hundredths of a second (e.g., 7 = 70ms)
}

export function encodeAnimatedGif(width: number, height: number, frames: GifFrame[]): Blob {
  const out: number[] = [];
  const pushStr = (s: string) => {
    for (let i = 0; i < s.length; i++) out.push(s.charCodeAt(i));
  };
  const pushU16 = (v: number) => {
    out.push(v & 0xff, (v >> 8) & 0xff);
  };

  // GIF89a Header
  pushStr('GIF89a');

  // Logical Screen Descriptor
  pushU16(width);
  pushU16(height);
  // Global Color Table Flag (1), Color Res (7), Sort (0), Size of GCT (4 => 2^(4+1) = 32 colors)
  out.push(0b11110100);
  out.push(0); // Background Color Index
  out.push(0); // Pixel Aspect Ratio

  // Global Color Table (32 * 3 = 96 bytes)
  for (let i = 0; i < 32; i++) {
    const [r, g, b] = PALETTE_RGB[i];
    out.push(r, g, b);
  }

  // Netscape 2.0 Application Extension for infinite looping
  out.push(0x21, 0xff, 11);
  pushStr('NETSCAPE2.0');
  out.push(3, 1);
  pushU16(0); // loop forever
  out.push(0);

  const minCodeSize = 5; // 2^5 = 32 colors

  for (const frame of frames) {
    // Graphic Control Extension
    out.push(0x21, 0xf9, 4);
    out.push(0x04); // Dispose: do not dispose
    pushU16(frame.delayCs);
    out.push(0); // Transparent color index
    out.push(0); // Block terminator

    // Image Descriptor
    out.push(0x2c);
    pushU16(0);
    pushU16(0);
    pushU16(width);
    pushU16(height);
    out.push(0); // No local color table

    // Quantize frame RGBA -> palette indices
    const data = frame.imageData.data;
    const indices = new Uint8Array(width * height);
    for (let p = 0; p < width * height; p++) {
      const off = p * 4;
      indices[p] = nearestColorIndex(data[off], data[off + 1], data[off + 2]);
    }

    out.push(minCodeSize);
    const lzwBytes = lzwEncode(indices, minCodeSize);
    for (let offset = 0; offset < lzwBytes.length; offset += 255) {
      const chunkLen = Math.min(255, lzwBytes.length - offset);
      out.push(chunkLen);
      for (let k = 0; k < chunkLen; k++) {
        out.push(lzwBytes[offset + k]);
      }
    }
    out.push(0); // Block terminator
  }

  out.push(0x3b); // GIF Trailer
  return new Blob([new Uint8Array(out)], { type: 'image/gif' });
}
