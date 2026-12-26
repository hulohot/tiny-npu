// Signed INT16 vector residual, multiply, SiLU and fused SwiGLU.
// Three explicit signed binary points, nearest-even output saturation.
// Sigmoid Q16 ROM with piecewise linear interpolation, no runtime floats.
`timescale 1ns/1ps
module vec_precision_mem_engine #(
    parameter int DATA_WIDTH=8
)(
    input logic clk,rst_n,start,
    input logic [2:0] operation,
    input logic signed [7:0] frac_a,frac_b,frac_y,
    input logic [15:0] count,src_a,src_b,dst,
    output logic busy,done,
    output logic [15:0] rd_addr,rd_addr_b,
    input logic [DATA_WIDTH-1:0] rd_data,rd_data_b,
    output logic rd_en,rd_en_b,
    output logic [15:0] wr_addr,
    output logic [DATA_WIDTH-1:0] wr_data,
    output logic wr_en
);
    typedef enum logic [3:0] {IDLE,READ_BYTES,CAPTURE,BASE,ABS_Q8,LUT_READ,INTERP,SIG_MUL,RESCALE,WRITE_BYTES,COMPLETE} state_t;
    state_t state;
    logic [2:0] op;
    logic signed [7:0] fa,fb,fy;
    logic [15:0] a_base,b_base,y_base,n,index;
    logic high_byte;
    logic signed [15:0] a,b,result;
    logic signed [63:0] base_value,final_value;
    logic signed [7:0] final_exp;
    logic [63:0] x_abs,x_q8;
    logic signed [7:0] x_exp;
    logic [16:0] sigmoid;
    logic [33:0] lut_hold;
    logic [20:0] interp_num;
    logic [16:0] sigmoid_pos;
    logic [31:0] bytes_total,a_end,b_end,y_end;
    logic legal,needs_b;
    // Saturating nearest-even scaling with bounded 64-bit magnitude.
    function automatic [63:0] rne_right(input [63:0] mag,input [7:0] sh);
        logic [63:0] q,half,mask;
        begin
            if(sh==0) rne_right=mag;
            else if(sh>=8'd64) rne_right=0;
            else begin
                q=mag>>sh;half=64'd1<<(sh-1'b1);mask=half-1'b1;
                rne_right=q+64'((|(mag&half)) && ((|(mag&mask)) || q[0]));
            end
        end
    endfunction
    function automatic signed [15:0] quant16(input signed [63:0] value,input signed [7:0] exponent);
        logic [63:0] mag,q,limit;
        begin
            mag=value<0 ? $unsigned(-value) : $unsigned(value);
            limit=value<0 ? 64'd32768 : 64'd32767;
            if(exponent>=0) begin
                if(mag==0) q=0;
                else if(exponent>8'sd15 || mag>(limit>>$unsigned(exponent))) q=limit;
                else q=mag<<$unsigned(exponent);
            end else q=rne_right(mag,$unsigned(-exponent));
            if(q>limit) q=limit;
            quant16=value<0 ? -$signed(q[15:0]) : $signed(q[15:0]);
        end
    endfunction
    // Adjacent samples of round-to-even(65536*sigmoid(i/16)).
    // Generated offline with high precision; index 0..255 covers [0,16).
    function automatic [33:0] sigmoid_pair(input [7:0] idx);
        case(idx)
            8'd0: sigmoid_pair = {17'd32768,17'd33792};
            8'd1: sigmoid_pair = {17'd33792,17'd34813};
            8'd2: sigmoid_pair = {17'd34813,17'd35831};
            8'd3: sigmoid_pair = {17'd35831,17'd36843};
            8'd4: sigmoid_pair = {17'd36843,17'd37847};
            8'd5: sigmoid_pair = {17'd37847,17'd38841};
            8'd6: sigmoid_pair = {17'd38841,17'd39824};
            8'd7: sigmoid_pair = {17'd39824,17'd40793};
            8'd8: sigmoid_pair = {17'd40793,17'd41748};
            8'd9: sigmoid_pair = {17'd41748,17'd42687};
            8'd10: sigmoid_pair = {17'd42687,17'd43608};
            8'd11: sigmoid_pair = {17'd43608,17'd44511};
            8'd12: sigmoid_pair = {17'd44511,17'd45393};
            8'd13: sigmoid_pair = {17'd45393,17'd46254};
            8'd14: sigmoid_pair = {17'd46254,17'd47094};
            8'd15: sigmoid_pair = {17'd47094,17'd47911};
            8'd16: sigmoid_pair = {17'd47911,17'd48704};
            8'd17: sigmoid_pair = {17'd48704,17'd49474};
            8'd18: sigmoid_pair = {17'd49474,17'd50220};
            8'd19: sigmoid_pair = {17'd50220,17'd50941};
            8'd20: sigmoid_pair = {17'd50941,17'd51638};
            8'd21: sigmoid_pair = {17'd51638,17'd52310};
            8'd22: sigmoid_pair = {17'd52310,17'd52957};
            8'd23: sigmoid_pair = {17'd52957,17'd53581};
            8'd24: sigmoid_pair = {17'd53581,17'd54179};
            8'd25: sigmoid_pair = {17'd54179,17'd54754};
            8'd26: sigmoid_pair = {17'd54754,17'd55306};
            8'd27: sigmoid_pair = {17'd55306,17'd55834};
            8'd28: sigmoid_pair = {17'd55834,17'd56339};
            8'd29: sigmoid_pair = {17'd56339,17'd56822};
            8'd30: sigmoid_pair = {17'd56822,17'd57284};
            8'd31: sigmoid_pair = {17'd57284,17'd57724};
            8'd32: sigmoid_pair = {17'd57724,17'd58144};
            8'd33: sigmoid_pair = {17'd58144,17'd58544};
            8'd34: sigmoid_pair = {17'd58544,17'd58925};
            8'd35: sigmoid_pair = {17'd58925,17'd59287};
            8'd36: sigmoid_pair = {17'd59287,17'd59632};
            8'd37: sigmoid_pair = {17'd59632,17'd59959};
            8'd38: sigmoid_pair = {17'd59959,17'd60270};
            8'd39: sigmoid_pair = {17'd60270,17'd60565};
            8'd40: sigmoid_pair = {17'd60565,17'd60844};
            8'd41: sigmoid_pair = {17'd60844,17'd61109};
            8'd42: sigmoid_pair = {17'd61109,17'd61360};
            8'd43: sigmoid_pair = {17'd61360,17'd61598};
            8'd44: sigmoid_pair = {17'd61598,17'd61823};
            8'd45: sigmoid_pair = {17'd61823,17'd62036};
            8'd46: sigmoid_pair = {17'd62036,17'd62238};
            8'd47: sigmoid_pair = {17'd62238,17'd62428};
            8'd48: sigmoid_pair = {17'd62428,17'd62608};
            8'd49: sigmoid_pair = {17'd62608,17'd62778};
            8'd50: sigmoid_pair = {17'd62778,17'd62938};
            8'd51: sigmoid_pair = {17'd62938,17'd63090};
            8'd52: sigmoid_pair = {17'd63090,17'd63233};
            8'd53: sigmoid_pair = {17'd63233,17'd63368};
            8'd54: sigmoid_pair = {17'd63368,17'd63495};
            8'd55: sigmoid_pair = {17'd63495,17'd63615};
            8'd56: sigmoid_pair = {17'd63615,17'd63728};
            8'd57: sigmoid_pair = {17'd63728,17'd63835};
            8'd58: sigmoid_pair = {17'd63835,17'd63935};
            8'd59: sigmoid_pair = {17'd63935,17'd64030};
            8'd60: sigmoid_pair = {17'd64030,17'd64119};
            8'd61: sigmoid_pair = {17'd64119,17'd64203};
            8'd62: sigmoid_pair = {17'd64203,17'd64283};
            8'd63: sigmoid_pair = {17'd64283,17'd64357};
            8'd64: sigmoid_pair = {17'd64357,17'd64427};
            8'd65: sigmoid_pair = {17'd64427,17'd64494};
            8'd66: sigmoid_pair = {17'd64494,17'd64556};
            8'd67: sigmoid_pair = {17'd64556,17'd64614};
            8'd68: sigmoid_pair = {17'd64614,17'd64669};
            8'd69: sigmoid_pair = {17'd64669,17'd64721};
            8'd70: sigmoid_pair = {17'd64721,17'd64770};
            8'd71: sigmoid_pair = {17'd64770,17'd64816};
            8'd72: sigmoid_pair = {17'd64816,17'd64859};
            8'd73: sigmoid_pair = {17'd64859,17'd64900};
            8'd74: sigmoid_pair = {17'd64900,17'd64938};
            8'd75: sigmoid_pair = {17'd64938,17'd64974};
            8'd76: sigmoid_pair = {17'd64974,17'd65008};
            8'd77: sigmoid_pair = {17'd65008,17'd65039};
            8'd78: sigmoid_pair = {17'd65039,17'd65069};
            8'd79: sigmoid_pair = {17'd65069,17'd65097};
            8'd80: sigmoid_pair = {17'd65097,17'd65124};
            8'd81: sigmoid_pair = {17'd65124,17'd65149};
            8'd82: sigmoid_pair = {17'd65149,17'd65172};
            8'd83: sigmoid_pair = {17'd65172,17'd65194};
            8'd84: sigmoid_pair = {17'd65194,17'd65215};
            8'd85: sigmoid_pair = {17'd65215,17'd65234};
            8'd86: sigmoid_pair = {17'd65234,17'd65252};
            8'd87: sigmoid_pair = {17'd65252,17'd65269};
            8'd88: sigmoid_pair = {17'd65269,17'd65285};
            8'd89: sigmoid_pair = {17'd65285,17'd65300};
            8'd90: sigmoid_pair = {17'd65300,17'd65315};
            8'd91: sigmoid_pair = {17'd65315,17'd65328};
            8'd92: sigmoid_pair = {17'd65328,17'd65341};
            8'd93: sigmoid_pair = {17'd65341,17'd65352};
            8'd94: sigmoid_pair = {17'd65352,17'd65364};
            8'd95: sigmoid_pair = {17'd65364,17'd65374};
            8'd96: sigmoid_pair = {17'd65374,17'd65384};
            8'd97: sigmoid_pair = {17'd65384,17'd65393};
            8'd98: sigmoid_pair = {17'd65393,17'd65402};
            8'd99: sigmoid_pair = {17'd65402,17'd65410};
            8'd100: sigmoid_pair = {17'd65410,17'd65417};
            8'd101: sigmoid_pair = {17'd65417,17'd65425};
            8'd102: sigmoid_pair = {17'd65425,17'd65431};
            8'd103: sigmoid_pair = {17'd65431,17'd65438};
            8'd104: sigmoid_pair = {17'd65438,17'd65444};
            8'd105: sigmoid_pair = {17'd65444,17'd65449};
            8'd106: sigmoid_pair = {17'd65449,17'd65454};
            8'd107: sigmoid_pair = {17'd65454,17'd65459};
            8'd108: sigmoid_pair = {17'd65459,17'd65464};
            8'd109: sigmoid_pair = {17'd65464,17'd65468};
            8'd110: sigmoid_pair = {17'd65468,17'd65472};
            8'd111: sigmoid_pair = {17'd65472,17'd65476};
            8'd112: sigmoid_pair = {17'd65476,17'd65480};
            8'd113: sigmoid_pair = {17'd65480,17'd65483};
            8'd114: sigmoid_pair = {17'd65483,17'd65486};
            8'd115: sigmoid_pair = {17'd65486,17'd65489};
            8'd116: sigmoid_pair = {17'd65489,17'd65492};
            8'd117: sigmoid_pair = {17'd65492,17'd65495};
            8'd118: sigmoid_pair = {17'd65495,17'd65497};
            8'd119: sigmoid_pair = {17'd65497,17'd65500};
            8'd120: sigmoid_pair = {17'd65500,17'd65502};
            8'd121: sigmoid_pair = {17'd65502,17'd65504};
            8'd122: sigmoid_pair = {17'd65504,17'd65506};
            8'd123: sigmoid_pair = {17'd65506,17'd65508};
            8'd124: sigmoid_pair = {17'd65508,17'd65509};
            8'd125: sigmoid_pair = {17'd65509,17'd65511};
            8'd126: sigmoid_pair = {17'd65511,17'd65513};
            8'd127: sigmoid_pair = {17'd65513,17'd65514};
            8'd128: sigmoid_pair = {17'd65514,17'd65515};
            8'd129: sigmoid_pair = {17'd65515,17'd65517};
            8'd130: sigmoid_pair = {17'd65517,17'd65518};
            8'd131: sigmoid_pair = {17'd65518,17'd65519};
            8'd132: sigmoid_pair = {17'd65519,17'd65520};
            8'd133: sigmoid_pair = {17'd65520,17'd65521};
            8'd134: sigmoid_pair = {17'd65521,17'd65522};
            8'd135: sigmoid_pair = {17'd65522,17'd65523};
            8'd136: sigmoid_pair = {17'd65523,17'd65523};
            8'd137: sigmoid_pair = {17'd65523,17'd65524};
            8'd138: sigmoid_pair = {17'd65524,17'd65525};
            8'd139: sigmoid_pair = {17'd65525,17'd65526};
            8'd140: sigmoid_pair = {17'd65526,17'd65526};
            8'd141: sigmoid_pair = {17'd65526,17'd65527};
            8'd142: sigmoid_pair = {17'd65527,17'd65527};
            8'd143: sigmoid_pair = {17'd65527,17'd65528};
            8'd144: sigmoid_pair = {17'd65528,17'd65528};
            8'd145: sigmoid_pair = {17'd65528,17'd65529};
            8'd146: sigmoid_pair = {17'd65529,17'd65529};
            8'd147: sigmoid_pair = {17'd65529,17'd65530};
            8'd148: sigmoid_pair = {17'd65530,17'd65530};
            8'd149: sigmoid_pair = {17'd65530,17'd65530};
            8'd150: sigmoid_pair = {17'd65530,17'd65531};
            8'd151: sigmoid_pair = {17'd65531,17'd65531};
            8'd152: sigmoid_pair = {17'd65531,17'd65531};
            8'd153: sigmoid_pair = {17'd65531,17'd65532};
            8'd154: sigmoid_pair = {17'd65532,17'd65532};
            8'd155: sigmoid_pair = {17'd65532,17'd65532};
            8'd156: sigmoid_pair = {17'd65532,17'd65532};
            8'd157: sigmoid_pair = {17'd65532,17'd65533};
            8'd158: sigmoid_pair = {17'd65533,17'd65533};
            8'd159: sigmoid_pair = {17'd65533,17'd65533};
            8'd160: sigmoid_pair = {17'd65533,17'd65533};
            8'd161: sigmoid_pair = {17'd65533,17'd65533};
            8'd162: sigmoid_pair = {17'd65533,17'd65534};
            8'd163: sigmoid_pair = {17'd65534,17'd65534};
            8'd164: sigmoid_pair = {17'd65534,17'd65534};
            8'd165: sigmoid_pair = {17'd65534,17'd65534};
            8'd166: sigmoid_pair = {17'd65534,17'd65534};
            8'd167: sigmoid_pair = {17'd65534,17'd65534};
            8'd168: sigmoid_pair = {17'd65534,17'd65534};
            8'd169: sigmoid_pair = {17'd65534,17'd65534};
            8'd170: sigmoid_pair = {17'd65534,17'd65535};
            8'd171: sigmoid_pair = {17'd65535,17'd65535};
            8'd172: sigmoid_pair = {17'd65535,17'd65535};
            8'd173: sigmoid_pair = {17'd65535,17'd65535};
            8'd174: sigmoid_pair = {17'd65535,17'd65535};
            8'd175: sigmoid_pair = {17'd65535,17'd65535};
            8'd176: sigmoid_pair = {17'd65535,17'd65535};
            8'd177: sigmoid_pair = {17'd65535,17'd65535};
            8'd178: sigmoid_pair = {17'd65535,17'd65535};
            8'd179: sigmoid_pair = {17'd65535,17'd65535};
            8'd180: sigmoid_pair = {17'd65535,17'd65535};
            8'd181: sigmoid_pair = {17'd65535,17'd65535};
            8'd182: sigmoid_pair = {17'd65535,17'd65535};
            8'd183: sigmoid_pair = {17'd65535,17'd65535};
            8'd184: sigmoid_pair = {17'd65535,17'd65535};
            8'd185: sigmoid_pair = {17'd65535,17'd65535};
            8'd186: sigmoid_pair = {17'd65535,17'd65535};
            8'd187: sigmoid_pair = {17'd65535,17'd65535};
            8'd188: sigmoid_pair = {17'd65535,17'd65536};
            8'd189: sigmoid_pair = {17'd65536,17'd65536};
            8'd190: sigmoid_pair = {17'd65536,17'd65536};
            8'd191: sigmoid_pair = {17'd65536,17'd65536};
            8'd192: sigmoid_pair = {17'd65536,17'd65536};
            8'd193: sigmoid_pair = {17'd65536,17'd65536};
            8'd194: sigmoid_pair = {17'd65536,17'd65536};
            8'd195: sigmoid_pair = {17'd65536,17'd65536};
            8'd196: sigmoid_pair = {17'd65536,17'd65536};
            8'd197: sigmoid_pair = {17'd65536,17'd65536};
            8'd198: sigmoid_pair = {17'd65536,17'd65536};
            8'd199: sigmoid_pair = {17'd65536,17'd65536};
            8'd200: sigmoid_pair = {17'd65536,17'd65536};
            8'd201: sigmoid_pair = {17'd65536,17'd65536};
            8'd202: sigmoid_pair = {17'd65536,17'd65536};
            8'd203: sigmoid_pair = {17'd65536,17'd65536};
            8'd204: sigmoid_pair = {17'd65536,17'd65536};
            8'd205: sigmoid_pair = {17'd65536,17'd65536};
            8'd206: sigmoid_pair = {17'd65536,17'd65536};
            8'd207: sigmoid_pair = {17'd65536,17'd65536};
            8'd208: sigmoid_pair = {17'd65536,17'd65536};
            8'd209: sigmoid_pair = {17'd65536,17'd65536};
            8'd210: sigmoid_pair = {17'd65536,17'd65536};
            8'd211: sigmoid_pair = {17'd65536,17'd65536};
            8'd212: sigmoid_pair = {17'd65536,17'd65536};
            8'd213: sigmoid_pair = {17'd65536,17'd65536};
            8'd214: sigmoid_pair = {17'd65536,17'd65536};
            8'd215: sigmoid_pair = {17'd65536,17'd65536};
            8'd216: sigmoid_pair = {17'd65536,17'd65536};
            8'd217: sigmoid_pair = {17'd65536,17'd65536};
            8'd218: sigmoid_pair = {17'd65536,17'd65536};
            8'd219: sigmoid_pair = {17'd65536,17'd65536};
            8'd220: sigmoid_pair = {17'd65536,17'd65536};
            8'd221: sigmoid_pair = {17'd65536,17'd65536};
            8'd222: sigmoid_pair = {17'd65536,17'd65536};
            8'd223: sigmoid_pair = {17'd65536,17'd65536};
            8'd224: sigmoid_pair = {17'd65536,17'd65536};
            8'd225: sigmoid_pair = {17'd65536,17'd65536};
            8'd226: sigmoid_pair = {17'd65536,17'd65536};
            8'd227: sigmoid_pair = {17'd65536,17'd65536};
            8'd228: sigmoid_pair = {17'd65536,17'd65536};
            8'd229: sigmoid_pair = {17'd65536,17'd65536};
            8'd230: sigmoid_pair = {17'd65536,17'd65536};
            8'd231: sigmoid_pair = {17'd65536,17'd65536};
            8'd232: sigmoid_pair = {17'd65536,17'd65536};
            8'd233: sigmoid_pair = {17'd65536,17'd65536};
            8'd234: sigmoid_pair = {17'd65536,17'd65536};
            8'd235: sigmoid_pair = {17'd65536,17'd65536};
            8'd236: sigmoid_pair = {17'd65536,17'd65536};
            8'd237: sigmoid_pair = {17'd65536,17'd65536};
            8'd238: sigmoid_pair = {17'd65536,17'd65536};
            8'd239: sigmoid_pair = {17'd65536,17'd65536};
            8'd240: sigmoid_pair = {17'd65536,17'd65536};
            8'd241: sigmoid_pair = {17'd65536,17'd65536};
            8'd242: sigmoid_pair = {17'd65536,17'd65536};
            8'd243: sigmoid_pair = {17'd65536,17'd65536};
            8'd244: sigmoid_pair = {17'd65536,17'd65536};
            8'd245: sigmoid_pair = {17'd65536,17'd65536};
            8'd246: sigmoid_pair = {17'd65536,17'd65536};
            8'd247: sigmoid_pair = {17'd65536,17'd65536};
            8'd248: sigmoid_pair = {17'd65536,17'd65536};
            8'd249: sigmoid_pair = {17'd65536,17'd65536};
            8'd250: sigmoid_pair = {17'd65536,17'd65536};
            8'd251: sigmoid_pair = {17'd65536,17'd65536};
            8'd252: sigmoid_pair = {17'd65536,17'd65536};
            8'd253: sigmoid_pair = {17'd65536,17'd65536};
            8'd254: sigmoid_pair = {17'd65536,17'd65536};
            8'd255: sigmoid_pair = {17'd65536,17'd65536};
            default: sigmoid_pair={17'd32768,17'd33792};
        endcase
    endfunction
    assign busy=state!=IDLE;
    assign done=state==COMPLETE;
    assign needs_b=op!=3'd3;
    assign rd_addr=a_base+(index<<1)+16'(high_byte);
    assign rd_addr_b=b_base+(index<<1)+16'(high_byte);
    assign wr_addr=y_base+(index<<1)+16'(high_byte);
    assign rd_en=state==READ_BYTES;
    assign rd_en_b=rd_en && needs_b;
    assign wr_en=state==WRITE_BYTES;
    assign wr_data=high_byte ? DATA_WIDTH'(result[15:8]) : DATA_WIDTH'(result[7:0]);
    assign bytes_total=32'(count)<<1;
    assign a_end=32'(src_a)+bytes_total;
    assign b_end=32'(src_b)+bytes_total;
    assign y_end=32'(dst)+bytes_total;
    assign legal=operation>=3'd1 && operation<=3'd4 && count!=0 &&
        frac_a>=-8'sd16 && frac_a<=8'sd16 && frac_b>=-8'sd16 && frac_b<=8'sd16 && frac_y>=-8'sd16 && frac_y<=8'sd16 &&
        a_end<=32'd65536 && y_end<=32'd65536 &&
        (src_a==dst || a_end<=32'(dst) || y_end<=32'(src_a)) &&
        (operation==3'd3 || (b_end<=32'd65536 && (src_b==dst || b_end<=32'(dst) || y_end<=32'(src_b))));
    assign x_abs=a<0 ? $unsigned(-64'(a)) : $unsigned(64'(a));
    assign x_exp=8'sd8-fa;
    // Interpolated sigmoid magnitude (Q16), x_q8 low 4 bits are fraction.
    assign interp_num=(21'(lut_hold[33:17])<<4)+(21'(lut_hold[16:0]-lut_hold[33:17])*21'(x_q8[3:0]));
    assign sigmoid_pos=x_q8>=64'd4096 ? 17'd65536 :
        17'(rne_right(64'(interp_num),8'd4));
    always_ff @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            state<=IDLE;op<='0;fa<='0;fb<='0;fy<='0;
            a_base<='0;b_base<='0;y_base<='0;n<='0;index<='0;high_byte<=0;
            a<='0;b<='0;result<='0;base_value<='0;final_value<='0;final_exp<='0;
            x_q8<='0;sigmoid<='0;lut_hold<='0;
        end else begin
            case(state)
                IDLE: if(start) begin
                    op<=operation;fa<=frac_a;fb<=frac_b;fy<=frac_y;
                    a_base<=src_a;b_base<=src_b;y_base<=dst;n<=count;index<='0;high_byte<=0;
                    state<=legal ? READ_BYTES : COMPLETE;
                end
                READ_BYTES: state<=CAPTURE;
                CAPTURE: begin
                    if(!high_byte) begin
                        a[7:0]<=rd_data;if(needs_b)b[7:0]<=rd_data_b;
                        high_byte<=1;state<=READ_BYTES;
                    end else begin
                        a[15:8]<=rd_data;if(needs_b)b[15:8]<=rd_data_b;
                        high_byte<=0;state<=BASE;
                    end
                end
                BASE: begin
                    case(op)
                        3'd1: begin
                            final_value<=($signed(64'(a))<<<$unsigned(8'sd16-fa))+($signed(64'(b))<<<$unsigned(8'sd16-fb));
                            final_exp<=fy-8'sd16;state<=RESCALE;
                        end
                        3'd2: begin final_value<=$signed(64'(a))*$signed(64'(b));final_exp<=fy-fa-fb;state<=RESCALE;end
                        default: begin
                            base_value<=op==3'd3 ? $signed(64'(a)) : $signed(64'(a))*$signed(64'(b));
                            state<=ABS_Q8;
                        end
                    endcase
                end
                ABS_Q8: begin
                    x_q8<=x_exp>=0 ? x_abs<<$unsigned(x_exp) : rne_right(x_abs,$unsigned(-x_exp));
                    state<=LUT_READ;
                end
                LUT_READ: begin lut_hold<=sigmoid_pair(x_q8[11:4]);state<=INTERP;end
                INTERP: begin sigmoid<=a<0 ? 17'd65536-sigmoid_pos : sigmoid_pos;state<=SIG_MUL;end
                SIG_MUL: begin
                    final_value<=base_value*$signed({1'b0,sigmoid});
                    final_exp<=op==3'd3 ? fy-fa-8'sd16 : fy-fa-fb-8'sd16;
                    state<=RESCALE;
                end
                RESCALE: begin result<=quant16(final_value,final_exp);state<=WRITE_BYTES;end
                WRITE_BYTES: begin
                    if(!high_byte) high_byte<=1;
                    else begin
                        high_byte<=0;
                        if(index==n-1'b1) state<=COMPLETE;
                        else begin index<=index+1'b1;state<=READ_BYTES;end
                    end
                end
                COMPLETE:state<=IDLE;
                default:state<=IDLE;
            endcase
        end
    end
endmodule
